from codecarbon import EmissionsTracker
import time
import multiprocessing
import os

# ==========================================
#   CALIFRAIS CARBON ESTIMATOR
#   Runs a 30-second stress test to estimate 
#   the cost of a full 12-hour night run.
# ==========================================

# Configuration
TEST_DURATION = 30  # Run test for 30 seconds
NIGHT_HOURS = 12    # We want to estimate for a full night

def heavy_computation(duration):
    """
    Simulates the solver's heavy math load (busy loop).
    """
    end_time = time.time() + duration
    while time.time() < end_time:
        _ = 3.14159 * 2.71828 ** 2.5  # Random math

def main():
    print(f"--- STARTING CARBON BENCHMARK ---")
    print(f"Measuring power draw for {TEST_DURATION} seconds...")
    print(f"Simulating full CPU load (like the solver)...")

    # 1. Initialize Tracker
    # We turn off saving to file since we just want the number now
    tracker = EmissionsTracker(save_to_file=False)
    tracker.start()

    # 2. Simulate the Solver (Full Load on all Cores)
    # The solver uses multiprocessing, so we must stress all cores to get accurate Watts.
    num_cores = multiprocessing.cpu_count()
    processes = []
    
    for _ in range(num_cores):
        p = multiprocessing.Process(target=heavy_computation, args=(TEST_DURATION,))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    # 3. Stop and Extrapolate
    emissions_kg = tracker.stop()
    energy_kwh = tracker._total_energy.kWh

    # 4. Calculate 12-Hour Estimates
    ratio = (NIGHT_HOURS * 3600) / TEST_DURATION
    
    total_energy = energy_kwh * ratio
    total_emissions = emissions_kg * ratio

    print(f"\n" + "="*40)
    print(f"   RESULTS (Extrapolated for {NIGHT_HOURS} Hours)")
    print(f"="*40)
    print(f"Device Used:        {num_cores} CPU Cores")
    print(f"Total Energy:       {total_energy:.4f} kWh")
    print(f"Carbon Footprint:   {total_emissions:.4f} kg CO2eq")
    print(f"="*40)
    print(f"\n[Use these numbers for your 'Sustainability Statement']")

if __name__ == "__main__":
    main()