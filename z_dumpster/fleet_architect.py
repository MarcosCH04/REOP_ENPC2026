import pandas as pd
import numpy as np
import math
import os

# --- CONFIGURATION ---
VEHICLES_FILE = 'vehicles.csv'
# Check Instance 3 with Fleet [Family 3, Family 2] (The "999" target)
CHECK_LIST = [
    (3, [2, 3]),
    (4, [2, 3, 3])
]

# --- CONSTANTS ---
RHO = 6.371e6

class VehicleFamily:
    def __init__(self, row):
        self.id = int(row['family'])
        self.max_capacity = float(row['max_capacity'])
        self.speed = float(row['speed'])
        self.parking_time = float(row['parking_time'])

class Order:
    def __init__(self, row, depot_lat):
        self.id = int(row['id'])
        self.lat = float(row['latitude'])
        self.lon = float(row['longitude'])
        self.weight = float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0
        self.duration = float(row['delivery_duration']) if pd.notna(row['delivery_duration']) else 0.0
        self.window_end = float(row['window_end']) if pd.notna(row['window_end']) else 86400.0 * 2
        
        self.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(self.lon)
        self.y = RHO * math.radians(self.lat)

def get_mst_distance(orders, depot):
    """Calculates Minimum Spanning Tree distance as a lower bound for travel."""
    points = [depot] + orders
    n = len(points)
    
    # Simple Prim's Algorithm
    visited = [False] * n
    min_dist = [float('inf')] * n
    min_dist[0] = 0
    mst_weight = 0
    
    for _ in range(n):
        u = -1
        curr_min = float('inf')
        for i in range(n):
            if not visited[i] and min_dist[i] < curr_min:
                curr_min = min_dist[i]
                u = i
        
        if u == -1: break
        visited[u] = True
        mst_weight += curr_min
        
        for v in range(n):
            if not visited[v]:
                # Manhattan Dist
                d = abs(points[u].x - points[v].x) + abs(points[u].y - points[v].y)
                if d < min_dist[v]:
                    min_dist[v] = d
                    
    # VRP Lower Bound = MST + distance to connect start/end to depot
    # Since depot is in MST, we add at least one return trip from the furthest node
    return mst_weight + 5000 # Buffer for return trip

def main():
    print("=== INFEASIBILITY CHECKER ===")
    
    if not os.path.exists(VEHICLES_FILE):
        print("vehicles.csv not found.")
        return
        
    v_df = pd.read_csv(VEHICLES_FILE)
    fam_map = {int(r['family']): VehicleFamily(r) for _, r in v_df.iterrows()}
    
    for inst_id, fleet_ids in CHECK_LIST:
        fname = f"instance_{inst_id:02d}.csv"
        print(f"\n>>> ANALYZING {fname} ...")
        
        if not os.path.exists(fname):
            print("File not found.")
            continue
            
        i_df = pd.read_csv(fname)
        d_row = i_df.iloc[0]
        depot = Order(d_row, d_row['latitude'])
        orders = [Order(r, d_row['latitude']) for _, r in i_df.iloc[1:].iterrows()]
        
        # 1. Capacity Check
        fleet = [fam_map[fid] for fid in fleet_ids]
        total_cap = sum(f.max_capacity for f in fleet)
        total_weight = sum(o.weight for o in orders)
        
        print(f"  [Capacity] Load: {total_weight:.0f} / Cap: {total_cap:.0f}")
        if total_weight > total_cap:
            print("  -> IMPOSSIBLE: Weight exceeds Capacity.")
            continue
        
        # 2. Time Budget Check
        # Max Time Window (usually defined by Depot's window or 24h)
        # Assuming depot implies the max shift length.
        # If not specified, we usually assume 24h (86400s) or the max window of any customer.
        max_window = max(o.window_end for o in orders)
        
        total_available_time = len(fleet) * max_window
        
        # Required Time
        total_service = sum(o.duration for o in orders)
        total_parking = len(orders) * fleet[0].parking_time # approx
        
        mst_dist = get_mst_distance(orders, depot)
        avg_speed = sum(f.speed for f in fleet) / len(fleet)
        min_travel_time = mst_dist / avg_speed
        
        total_required_time = total_service + total_parking + min_travel_time
        
        efficiency = (total_required_time / total_available_time) * 100
        
        print(f"  [Time] Required: {total_required_time/3600:.1f}h")
        print(f"  [Time] Available: {total_available_time/3600:.1f}h ({len(fleet)} trucks)")
        print(f"  [Time] Efficiency Load: {efficiency:.1f}%")
        
        if efficiency > 100:
            print("  -> IMPOSSIBLE: Not enough time even with teleportation.")
        elif efficiency > 90:
            print("  -> EXTREME: Requires near-perfect routing.")
        else:
            print("  -> FEASIBLE: Theoretically possible.")

if __name__ == "__main__":
    main()