import pandas as pd
import numpy as np
import math
import os

# --- CONFIGURATION ---
VEHICLES_FILE = 'vehicles.csv'
INSTANCE_RANGE = range(1, 11)
RHO = 6.371e6

# --- DATA CLASSES ---
class VehicleFamily:
    def __init__(self, row):
        self.id = int(row['family'])
        self.max_capacity = float(row['max_capacity'])
        self.rental_cost = float(row['rental_cost'])
        self.speed = float(row['speed'])
        self.parking_time = float(row['parking_time'])

class Order:
    def __init__(self, row, depot_lat):
        self.id = int(row['id'])
        self.lat = float(row['latitude'])
        self.lon = float(row['longitude'])
        self.weight = float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0
        self.duration = float(row['delivery_duration']) if pd.notna(row['delivery_duration']) else 0.0
        # Time windows
        self.window_end = float(row['window_end']) if pd.notna(row['window_end']) else float('inf')
        
        self.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(self.lon)
        self.y = RHO * math.radians(self.lat)

def get_dist(o1, o2):
    return abs(o1.x - o2.x) + abs(o1.y - o2.y)

def main():
    print(f"{'Instance':<15} | {'Weight LB':<10} | {'Time LB':<10} | {'Real LB':<10} | {'Explanation'}")
    print("-" * 80)
    
    if not os.path.exists(VEHICLES_FILE):
        print("vehicles.csv not found.")
        return
        
    v_df = pd.read_csv(VEHICLES_FILE)
    families = [VehicleFamily(row) for _, row in v_df.iterrows()]
    
    # Best truck for weight (Cheapest €/kg)
    best_weight_truck = min(families, key=lambda f: f.rental_cost / f.max_capacity)
    
    # Best truck for time (Cheapest €/sec available)? 
    # Usually just smallest truck if we need many, or largest if we are driver constrained.
    # Let's assume we use the cheapest truck (Family 1) to cover excess hours
    cheapest_truck = min(families, key=lambda f: f.rental_cost)
    fastest_truck = max(families, key=lambda f: f.speed)

    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        if not os.path.exists(inst_name): continue
        
        i_df = pd.read_csv(inst_name)
        depot_row = i_df.iloc[0]
        depot_lat = depot_row['latitude']
        depot_end = float(depot_row['window_end']) if pd.notna(depot_row['window_end']) else 86400.0 * 2
        
        # Parse orders
        orders = [Order(row, depot_lat) for _, row in i_df.iloc[1:].iterrows()]
        
        # 1. Weight Bound (Knapsack Approximation)
        total_weight = sum(o.weight for o in orders)
        min_trucks_weight = math.ceil(total_weight / best_weight_truck.max_capacity)
        cost_weight = min_trucks_weight * best_weight_truck.rental_cost
        
        # 2. Time Bound
        # Total Work = Sum(Service) + Sum(Parking) + Min Travel
        # Min Travel = MST (approx) / Max Speed
        
        total_service = sum(o.duration for o in orders)
        total_parking = len(orders) * fastest_truck.parking_time # Optimistic
        
        # MST Estimation for distance
        # Quick heuristic: Distance to nearest neighbor for every node
        # This is a weak lower bound for TSP but valid
        # Actually, let's just sum service + parking first, distance is extra
        
        total_work_seconds = total_service + total_parking
        
        # Max duration of one truck = Depot Window End - Start(0)
        # Assuming trucks can start at 0
        max_truck_duration = depot_end
        
        if max_truck_duration == 0: max_truck_duration = 3600 * 24 # Safety
        
        min_trucks_time = math.ceil(total_work_seconds / max_truck_duration)
        cost_time = min_trucks_time * cheapest_truck.rental_cost
        
        # 3. Decision
        real_lb = max(cost_weight, cost_time)
        reason = "Weight" if cost_weight >= cost_time else "Time"
        
        print(f"{inst_name:<15} | {cost_weight:<10.0f} | {cost_time:<10.0f} | {real_lb:<10.0f} | Driven by {reason}")

if __name__ == "__main__":
    main()