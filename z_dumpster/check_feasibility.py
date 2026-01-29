import pandas as pd
import numpy as np
import math
import sys
import os

# --- CONFIGURATION ---
INSTANCE_ID = 5  # The instance we want to check
TARGET_N = 6     # The target fleet size we are questioning
VEHICLES_FILE = 'vehicles.csv'

# --- CONSTANTS ---
RHO = 6.371e6

def load_data(inst_id):
    fname = f"instance_{inst_id:02d}.csv"
    if not os.path.exists(fname):
        print(f"Error: {fname} not found.")
        return None, None
    
    # Load Vehicles
    v_df = pd.read_csv(VEHICLES_FILE)
    # Find the "Best" vehicle for capacity (The biggest one)
    # We assume we can pick N of the biggest trucks available to give N=6 the best chance.
    max_cap_truck = v_df.loc[v_df['max_capacity'].idxmax()]
    
    # Load Instance
    i_df = pd.read_csv(fname)
    
    # Parse Orders
    orders = []
    depot_lat = i_df.iloc[0]['latitude']
    
    for _, row in i_df.iloc[1:].iterrows():
        o = {
            'id': int(row['id']),
            'weight': float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0,
            'duration': float(row['delivery_duration']) if pd.notna(row['delivery_duration']) else 0.0,
            'w_start': float(row['window_start']) if pd.notna(row['window_start']) else 0.0,
            'w_end': float(row['window_end']) if pd.notna(row['window_end']) else 86400.0 * 2
        }
        orders.append(o)
        
    return max_cap_truck, orders

def check_feasibility():
    print(f"--- FEASIBILITY CHECK: Instance {INSTANCE_ID} w/ N={TARGET_N} ---")
    
    truck, orders = load_data(INSTANCE_ID)
    if not truck is not None: return

    # 1. WEIGHT CHECK (Bin Packing Lower Bound)
    total_weight = sum(o['weight'] for o in orders)
    max_fleet_capacity = truck['max_capacity'] * TARGET_N
    
    print(f"\n[1] WEIGHT CHECK")
    print(f"    Total Order Weight:   {total_weight:,.0f} kg")
    print(f"    Max Fleet Capacity:   {max_fleet_capacity:,.0f} kg ({TARGET_N} x {truck['max_capacity']:.0f})")
    print(f"    Utilization:          {total_weight / max_fleet_capacity * 100:.2f}%")
    
    if total_weight > max_fleet_capacity:
        print(f"    -> IMPOSSIBLE. (Deficit: {total_weight - max_fleet_capacity:.0f} kg)")
    else:
        print(f"    -> FEASIBLE (Theoretically). Surplus: {max_fleet_capacity - total_weight:.0f} kg")

    # 2. TIME RESOURCE CHECK (Weak Lower Bound)
    # This ignores travel time, just checks if we have enough "shift hours" to do the service.
    # We assume the "shift" is effectively defined by the global time window range.
    
    total_service_time = sum(o['duration'] for o in orders)
    
    # Global Window (Earliest Start of any order to Latest End of any order)
    # Note: In reality, trucks start at 0 (Depot).
    global_end = max(o['w_end'] for o in orders)
    global_start = 0 # Trucks start at 0
    
    shift_duration = global_end - global_start
    total_available_time = shift_duration * TARGET_N
    
    print(f"\n[2] TIME RESOURCE CHECK (Service Only)")
    print(f"    Total Service Time:   {total_service_time:,.0f} s")
    print(f"    Max Available Time:   {total_available_time:,.0f} s")
    print(f"    Utilization:          {total_service_time / total_available_time * 100:.2f}%")
    
    if total_service_time > total_available_time:
        print(f"    -> IMPOSSIBLE. (Deficit: {total_service_time - total_available_time:.0f} s)")
    else:
        print(f"    -> FEASIBLE (Theoretically). But remember: Travel time is not included here!")

    # 3. BIN PACKING HEURISTIC (First Fit Decreasing)
    # Can we actually fit the distinct items into 6 bins? (Sometimes total weight fits, but items don't)
    print(f"\n[3] BIN PACKING SIMULATION (First Fit Decreasing)")
    
    weights = sorted([o['weight'] for o in orders], reverse=True)
    bins = [0.0] * TARGET_N
    cap = truck['max_capacity']
    possible = True
    
    for w in weights:
        placed = False
        for i in range(TARGET_N):
            if bins[i] + w <= cap:
                bins[i] += w
                placed = True
                break
        if not placed:
            possible = False
            break
            
    if possible:
        print(f"    -> FEASIBLE. Items fit into {TARGET_N} trucks using FFD heuristic.")
        print(f"       Bin Loads: {[int(b) for b in bins]}")
    else:
        print(f"    -> LIKELY IMPOSSIBLE. FFD Heuristic failed to pack items.")
        print(f"       (Note: Optimal packing might still work, but FFD is usually close)")

if __name__ == "__main__":
    check_feasibility()