import math
import numpy as np
import pandas as pd

# --- CONSTANTS ---
RHO = 6.371e6
OMEGA = 2 * math.pi / 86400

# --- MOCK DATA ---
# We use a synthetic vehicle with exaggerated traffic to clearly show the difference.
# In your real code, these come from vehicles.csv
class MockVehicle:
    def __init__(self):
        self.speed = 10.0 # m/s (approx 36 km/h)
        self.parking_time = 300.0 # 5 minutes
        
        # Synthetic Fourier Coefficients to create a "Morning Rush"
        # Gamma starts at 1.0, peaks at 3.0 around t=1500s, drops back to 1.0
        self.alpha = [1.5, -1.0, 0.5, 0.0] 
        self.beta = [0.0, 0.5, 0.2, 0.0]

    # --- OLD METHOD: FROZEN SNAPSHOT ---
    def get_traffic_factor(self, t):
        term1 = OMEGA * t
        term2 = 2 * term1
        term3 = 3 * term1
        gamma = (self.alpha[0] +
                 self.alpha[1] * math.cos(term1) + self.beta[1] * math.sin(term1) +
                 self.alpha[2] * math.cos(term2) + self.beta[2] * math.sin(term2) +
                 self.alpha[3] * math.cos(term3) + self.beta[3] * math.sin(term3))
        return max(0.1, gamma)

    def get_duration_old(self, start_t, distance):
        # Calculates reference time and multiplies by gamma at START
        ref_time = (distance / self.speed) + self.parking_time
        gamma = self.get_traffic_factor(start_t)
        return ref_time * gamma

    # --- NEW METHOD: ANALYTICAL INTEGRAL ---
    def _primitive(self, t):
        # Anti-derivative G(t)
        val = self.alpha[0] * t
        for k in range(1, 4):
            kw = k * OMEGA
            term_val = (self.alpha[k] * math.sin(kw * t) - 
                        self.beta[k] * math.cos(kw * t)) / kw
            val += term_val
        return val

    def get_duration_new(self, start_t, distance):
        # Integrates gamma over the trip
        ref_driving_time = distance / self.speed
        t_end_ref = start_t + ref_driving_time
        weighted_time = self._primitive(t_end_ref) - self._primitive(start_t)
        return weighted_time + self.parking_time

def main():
    print("=========================================================")
    print("   PHYSICS BENCHMARK: FROZEN VS INTEGRAL TRAFFIC MODEL   ")
    print("=========================================================")
    
    truck = MockVehicle()
    dist = 20000.0 # 20 km trip
    
    print(f"Trip Distance: {dist/1000:.1f} km")
    print(f"Base Speed: {truck.speed*3.6:.1f} km/h")
    print("Simulating departures from T=0 to T=3600 (1 hour)...\n")
    
    print(f"{'Depart':<8} | {'Traffic(t)':<10} | {'Old Time':<10} | {'New Time':<10} | {'Error':<8} | {'Verdict'}")
    print("-" * 75)
    
    max_error = 0.0
    
    # Check every 5 minutes (300 seconds)
    for t in range(0, 3601, 300):
        # 1. Calculate Old Way
        duration_old = truck.get_duration_old(t, dist)
        arrival_old = t + duration_old
        
        # 2. Calculate New Way
        duration_new = truck.get_duration_new(t, dist)
        arrival_new = t + duration_new
        
        # Metrics
        gamma_start = truck.get_traffic_factor(t)
        diff = duration_old - duration_new
        if abs(diff) > max_error: max_error = abs(diff)
        
        # Verdict: Does the old model Overestimate or Underestimate?
        verdict = "OK"
        if diff > 60: verdict = "OVER (Pessimistic)"
        elif diff < -60: verdict = "UNDER (Optimistic)"
        
        print(f"{t:<8} | {gamma_start:<10.2f} | {duration_old/60:<10.1f}m | {duration_new/60:<10.1f}m | {diff/60:<7.1f}m | {verdict}")

    print("-" * 75)
    print(f"\nMAXIMUM ERROR: {max_error/60:.1f} minutes")
    
    if max_error > 300: # If error > 5 mins
        print("\n>>> CONCLUSION: CRITICAL DIFFERENCE")
        print("The old model is wildly inaccurate during traffic changes.")
        print("It creates 'Ghost Traffic' that doesn't exist (Overestimating)")
        print("or ignores traffic jams that do exist (Underestimating).")
        print("UPGRADE RECOMMENDED.")
    else:
        print("\n>>> CONCLUSION: MINIMAL DIFFERENCE")
        print("The approximation is 'good enough'. No need to upgrade.")

if __name__ == "__main__":
    main()