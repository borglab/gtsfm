"""
Distributed Dask Cluster Test with PostgreSQL Integration and YAML Configuration

This module implements a toy test example for setting up and running a distributed Dask cluster
with the following components:
- Local Dask scheduler with dashboard
- Remote Dask workers connected via SSH tunnels
- PostgreSQL database integration for storing computation results
- YAML-based configuration management

Key Features:
- Automatic port conflict detection and resolution
- SSH tunnel establishment for secure remote worker communication
- Database initialization and result storage
- Configurable worker and scheduler settings via YAML

Architecture:
1. Local machine runs the Dask scheduler and PostgreSQL database
2. SSH tunnels are established to remote servers for secure communication
3. Remote workers connect to the local scheduler through the tunnels
4. Workers execute tasks and store results directly in the PostgreSQL database
5. All configuration is externalized to a YAML file for easy modification

Author: Zongyue Liu
"""

import datetime
import socket
import time
from functools import partial
from typing import Any, Dict

import dask.distributed
import psycopg2
from dotenv import load_dotenv

from gtsfm.utils.ssh_tunneling import SSHTunnelManager


def initialize_database(db_params: Dict[str, Any]) -> bool:
    """Create or reset the required database table"""
    try:
        conn = psycopg2.connect(**db_params)
        cursor = conn.cursor()
        # Drop the table first to ensure we create it with the correct schema
        cursor.execute("DROP TABLE IF EXISTS squared_numbers")

        # Create the table with all required columns
        cursor.execute("""
        CREATE TABLE squared_numbers (
            id SERIAL PRIMARY KEY,
            original_number INTEGER NOT NULL,
            squared_number INTEGER NOT NULL,
            worker_name VARCHAR(255),
            processed_time TIMESTAMP
        )
        """)

        conn.commit()
        cursor.close()
        conn.close()
        print("Database table created successfully with proper schema")
        return True
    except Exception as e:
        print(f"Failed to initialize database: {e}")
        return False


def square_and_store(x: int, db_params: Dict[str, Any]) -> int:
    """Square a number and store the result in PostgreSQL database"""

    # Get worker information
    worker_name = socket.gethostname()
    current_time = datetime.datetime.now()

    # Perform calculation
    result = x**2
    print(f"[WORKER {worker_name}] Starting: squaring {x} = {result} at {current_time}")

    # Add a small delay to simulate real work and allow task distribution
    time.sleep(0.1)

    try:
        # Connect to PostgreSQL from the worker
        conn = psycopg2.connect(**db_params)
        cursor = conn.cursor()

        # Insert result directly from worker with additional information
        cursor.execute(
            """
            INSERT INTO squared_numbers
            (original_number, squared_number, worker_name, processed_time)
            VALUES (%s, %s, %s, %s)
            """,
            (x, result, worker_name, current_time),
        )

        # Commit and close
        conn.commit()
        cursor.close()
        conn.close()
        print(f"[WORKER {worker_name}] Successfully stored result for {x}")

    except Exception as e:
        print(f"[WORKER {worker_name}] Failed to connect to database: {e}")

    print(f"[WORKER {worker_name}] About to return {result} for input {x}")

    return result


def get_results_from_db(db_params: Dict[str, Any]) -> None:
    """Query and display results from the database"""
    try:
        conn = psycopg2.connect(**db_params)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT original_number, squared_number, worker_name, processed_time
            FROM squared_numbers
            ORDER BY original_number
        """)
        db_results = cursor.fetchall()

        print("\nResults from PostgreSQL database:")
        print("Number | Square | Worker | Time")
        print("-" * 60)
        for row in db_results:
            original, squared, worker, timestamp = row
            print(f"{original:6d} | {squared:6d} | {worker:15s} | {timestamp}")

        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Failed to retrieve results from database: {e}")


def run_test_computation(db_params: Dict[str, Any], scheduler_port: int, worker_count: int) -> None:
    """Run the test computation on the cluster"""

    # Create Dask client
    print("[MAIN] Creating Dask client...")

    client = dask.distributed.Client(f"tcp://localhost:{scheduler_port}")
    print(f"[MAIN] Dask client created. Dashboard: {client.dashboard_link}")

    # Wait for all workers to connect
    print("[MAIN] Waiting for workers to connect...")

    client.wait_for_workers(worker_count, timeout=60)
    print(f"[MAIN] All {len(client.scheduler_info()['workers'])} workers connected!")

    # Initialize the database
    print("[MAIN] Initializing PostgreSQL database...")

    if not initialize_database(db_params):
        print("[MAIN] Failed to initialize database. Exiting.")
        raise RuntimeError("Database initialization failed")
    print("[MAIN] Database initialized successfully")

    # Submit jobs to workers - pass db_params as an argument using partial
    # Use more tasks to ensure distribution across workers
    num_tasks = 100
    print(f"[MAIN] Submitting {num_tasks} jobs to workers...")

    square_func = partial(square_and_store, db_params=db_params)
    futures = client.map(square_func, range(num_tasks))
    print(f"[MAIN] Submitted {len(futures)} tasks")

    print("[MAIN] Waiting for tasks to complete...")

    # Use wait with a timeout and check for errors
    done, not_done = dask.distributed.wait(futures, timeout=60)
    print(f"[MAIN] Wait completed! Tasks done: {len(done)}, Tasks pending: {len(not_done)}")

    if not_done:
        print(f"[MAIN] WARNING: {len(not_done)} tasks did not complete!")
        for i, future in enumerate(not_done):
            print(f"[MAIN]   Pending future {i}: {future}")

    # Collect results and check for exceptions
    print("[MAIN] Gathering results...")

    results = []
    for i, future in enumerate(futures):
        try:
            result = future.result(timeout=5)
            results.append(result)
        except Exception as e:
            print(f"[MAIN] Error in future {i}: {e}")
            import traceback

            traceback.print_exc()

    print(f"[MAIN] All {len(results)} results gathered successfully")

    # Display results from database (this runs on the LOCAL machine)
    print("\n[MAIN] Querying database from local machine...")

    get_results_from_db(db_params)

    # Show worker statistics
    print("\n[MAIN] Worker Statistics:")

    try:
        conn = psycopg2.connect(**db_params)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT worker_name, COUNT(*) as task_count
            FROM squared_numbers
            GROUP BY worker_name
            ORDER BY worker_name
        """)
        worker_stats = cursor.fetchall()
        print("Worker Name    | Tasks Processed")
        print("-" * 40)
        for worker, count in worker_stats:
            print(f"{worker:15s} | {count}")
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"Failed to get worker statistics: {e}")

    print("[MAIN] Closing client...")

    client.close()
    print("[MAIN] Client closed successfully")


def main() -> None:
    """Main function that orchestrates the entire test"""

    print("[MAIN] Starting main function...")

    load_dotenv()
    manager = SSHTunnelManager("gtsfm/configs/local_scheduler_postgres_remote_cluster.yaml")
    worker_count = len(manager.config["workers"])
    if not worker_count:
        raise ValueError("Configure at least one remote worker in DASK_WORKERS or the cluster YAML.")

    try:
        scheduler_port = manager.setup_complete_infrastructure()
        run_test_computation(manager.config["database"], scheduler_port, worker_count)
        print("[MAIN] Test computation complete!")

        # Keep main program running until user interrupts
        print("\n[MAIN] All services have been started and test completed.")
        print("[MAIN] Cluster will continue running. Press Ctrl+C to stop all services...")

        # Wait for Ctrl+C
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[MAIN] Termination signal received, cleaning up...")

    finally:
        manager.cleanup()


if __name__ == "__main__":
    main()
