import pandas as pd
import numpy as np
import math
import sys

# --- CONFIGURATION ---
INSTANCE_FILE = 'instance_08.csv'
VEHICLES_FILE = 'vehicles.csv'
# Replace this with the solution file you want to check
SOLUTION_FILE = 'solution_08.csv' 

# Constants from the Subject
RHO = 6.371e6  # Earth radius in meters

def load_data():
    """Parses vehicle parameters and order coordinates."""
    
    # 1. Load Vehicles
    try:
        v_df = pd.read_csv(VEHICLES_FILE)
        # Dictionary mapping family_id -> dict of costs
        vehicles = {}
        for _, row in v_df.iterrows():
            vehicles[int(row['family'])] = {
                'rental': float(row['rental_cost']),
                'fuel': float(row['fuel_cost']),
                'radius': float(row['radius_cost']),
                'capacity': float(row['max_capacity'])
            }
    except FileNotFoundError:
        print(f"Error: Could not find {VEHICLES_FILE}")
        sys.exit(1)

    # 2. Load Instance (Orders + Depot)
    try:
        i_df = pd.read_csv(INSTANCE_FILE)
    except FileNotFoundError:
        print(f"Error: Could not find {INSTANCE_FILE}")
        sys.exit(1)

    # 3. Coordinate Projection (Lat/Lon -> Meters)
    # Reference: Subject Page 2, Formula 
    # We project everything relative to the (0,0) of the map, 
    # but the scaling factor depends on Depot Latitude (phi_0).
    
    depot_row = i_df[i_df['id'] == 0].iloc[0]
    phi_0_deg = depot_row['latitude']
    phi_0_rad = math.radians(phi_0_deg)
    
    # Pre-compute conversion factor
    # x = rho * cos(phi_0) * rad(lambda)
    # y = rho * rad(phi)
    
    locations = {}
    
    for _, row in i_df.iterrows():
        oid = int(row['id'])
        lat = float(row['latitude'])
        lon = float(row['longitude'])
        
        y = RHO * math.radians(lat)
        x = RHO * math.cos(phi_0_rad) * math.radians(lon)
        
        locations[oid] = {'x': x, 'y': y, 'weight': row['order_weight'] if pd.notna(row['order_weight']) else 0}

    return vehicles, locations

def calculate_solution_cost(sol_file, vehicles, locations):
    try:
        sol_df = pd.read_csv(sol_file)
    except FileNotFoundError:
        print(f"Error: Could not find solution file {sol_file}")
        return

    total_cost = 0.0
    total_rental = 0.0
    total_fuel = 0.0
    total_radius = 0.0
    
    print(f"\n--- Checking {sol_file} ---")
    
    for idx, row in sol_df.iterrows():
        # Parse Route
        try:
            fam_id = int(row['family'])
            # Collect all 'order_X' columns that are not empty/NaN
            stops = []
            for col in sol_df.columns:
                if col.startswith('order_') and pd.notna(row[col]) and str(row[col]).strip() != '':
                    stops.append(int(row[col]))
        except ValueError:
            print(f"Skipping invalid row {idx}")
            continue

        if not stops:
            continue

        # Get Vehicle Costs
        if fam_id not in vehicles:
            print(f"Error: Unknown vehicle family {fam_id} in route {idx}")
            continue
        v_costs = vehicles[fam_id]
        
        # 1. Rental Cost 
        c_rental = v_costs['rental']
        
        # 2. Fuel Cost (Manhattan) 
        # Route: Depot(0) -> S1 -> S2 ... -> Sn -> Depot(0)
        route_sequence = [0] + stops + [0]
        dist_manhattan = 0.0
        
        for k in range(len(route_sequence) - 1):
            p1 = locations[route_sequence[k]]
            p2 = locations[route_sequence[k+1]]
            d_x = abs(p1['x'] - p2['x'])
            d_y = abs(p1['y'] - p2['y'])
            dist_manhattan += (d_x + d_y)
            
        c_fuel = v_costs['fuel'] * dist_manhattan
        
        # 3. Radius Cost (Euclidean) 
        # "1/2 * max Euclidean distance between any two orders" (Excluding depot)
        max_dist_sq = 0.0
        max_dist = 0.0
        
        if len(stops) > 1:
            # Brute force pair check (stops are usually < 20, so this is fast)
            coords = [(locations[s]['x'], locations[s]['y']) for s in stops]
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    dx = coords[i][0] - coords[j][0]
                    dy = coords[i][1] - coords[j][1]
                    d_euc = math.sqrt(dx*dx + dy*dy)
                    if d_euc > max_dist:
                        max_dist = d_euc
        
        c_radius = v_costs['radius'] * (0.5 * max_dist)
        
        # Route Total
        route_cost = c_rental + c_fuel + c_radius
        
        total_rental += c_rental
        total_fuel += c_fuel
        total_radius += c_radius
        total_cost += route_cost
        
        # Debug Print per Route
        # print(f"Route {idx+1} (Fam {fam_id}): Rent={c_rental:.1f}, Fuel={c_fuel:.1f}, Rad={c_radius:.1f} | Tot={route_cost:.2f}")

    print("-" * 40)
    print(f"Total Rental: {total_rental:10.2f}")
    print(f"Total Fuel:   {total_fuel:10.2f}")
    print(f"Total Radius: {total_radius:10.2f}")
    print("-" * 40)
    print(f"FINAL SCORE:  {total_cost:10.2f}")
    print("-" * 40)

if __name__ == "__main__":
    v, locs = load_data()
    calculate_solution_cost(SOLUTION_FILE, v, locs)