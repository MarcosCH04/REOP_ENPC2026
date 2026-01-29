import pandas as pd
import numpy as np
import math
import random
import time
import sys
import os
import itertools

# --- CONFIGURATION ---
VEHICLES_FILE = 'vehicles.csv'
INSTANCE_RANGE = range(1, 11)  # Run all instances
NUM_RUNS_PER_INSTANCE = 10
MAX_ITERATIONS = 4000

# --- CONSTANTS ---
RHO = 6.371e6

# --- DATA CLASSES ---

class VehicleFamily:
    def __init__(self, row):
        self.id = int(row['family'])
        self.max_capacity = float(row['max_capacity'])
        self.rental_cost = float(row['rental_cost'])
        self.fuel_cost = float(row['fuel_cost'])
        self.radius_cost = float(row['radius_cost'])
        self.speed = float(row['speed'])
        self.parking_time = float(row['parking_time'])

class Order:
    def __init__(self, row, depot_lat):
        self.id = int(row['id'])
        self.lat = float(row['latitude'])
        self.lon = float(row['longitude'])
        self.weight = float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0
        
        # Time Windows (Handle NaNs for Depot)
        self.window_start = float(row['window_start']) if pd.notna(row['window_start']) else 0.0
        self.window_end = float(row['window_end']) if pd.notna(row['window_end']) else 86400.0 * 2 # Large number if no end
        self.duration = float(row['delivery_duration']) if pd.notna(row['delivery_duration']) else 0.0
        
        # Projection
        self.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(self.lon)
        self.y = RHO * math.radians(self.lat)

class Route:
    def __init__(self, family, depot):
        self.family = family
        self.orders = []
        self.total_weight = 0.0
        self.depot = depot
        
    def add_order(self, order):
        self.orders.append(order)
        self.total_weight += order.weight

    def is_feasible(self):
        """
        Checks Capacity AND Time Windows.
        Travel Time metric: Manhattan Distance / Speed (matches Fuel cost logic).
        """
        # 1. Capacity Check
        if self.total_weight > self.family.max_capacity:
            return False

        # 2. Time Window Check
        current_time = 0.0 # Assume start at t=0
        current_loc = self.depot
        
        for order in self.orders:
            # Travel Time (Manhattan)
            dx = abs(current_loc.x - order.x)
            dy = abs(current_loc.y - order.y)
            dist = dx + dy
            travel_time = dist / self.family.speed
            
            arrival_time = current_time + travel_time
            
            # Check Deadline
            if arrival_time > order.window_end:
                return False
            
            # Wait if too early
            start_service = max(arrival_time, order.window_start)
            
            # Update time (Service + Parking)
            current_time = start_service + order.duration + self.family.parking_time
            current_loc = order
            
        return True

    def get_costs(self):
        # 1. Rental
        cost_rental = self.family.rental_cost
        
        # 2. Fuel (Manhattan)
        points = [self.depot] + self.orders + [self.depot]
        dist_manhattan = 0.0
        for k in range(len(points) - 1):
            dx = abs(points[k].x - points[k+1].x)
            dy = abs(points[k].y - points[k+1].y)
            dist_manhattan += (dx + dy)
        cost_fuel = self.family.fuel_cost * dist_manhattan

        # 3. Radius (Euclidean)
        max_diam = 0.0
        if len(self.orders) > 1:
            coords = [(o.x, o.y) for o in self.orders]
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    dx = coords[i][0] - coords[j][0]
                    dy = coords[i][1] - coords[j][1]
                    d_eucl = math.sqrt(dx*dx + dy*dy)
                    if d_eucl > max_diam:
                        max_diam = d_eucl
        
        cost_radius = self.family.radius_cost * (0.5 * max_diam)
        return cost_rental + cost_fuel + cost_radius

# --- CORE FUNCTIONS ---

def load_instance_data(instance_file):
    if not os.path.exists(instance_file):
        return None, None, None
        
    v_df = pd.read_csv(VEHICLES_FILE)
    families = [VehicleFamily(row) for _, row in v_df.iterrows()]
    
    i_df = pd.read_csv(instance_file)
    depot_row = i_df.iloc[0]
    depot_lat = depot_row['latitude']
    
    depot = Order(depot_row, depot_lat)
    # Recalculate depot x,y
    depot.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(depot.lon)
    depot.y = RHO * math.radians(depot.lat)
    
    orders = []
    for _, row in i_df.iloc[1:].iterrows():
        orders.append(Order(row, depot_lat))
        
    return families, orders, depot

def solve_best_fleet_mix(families, orders):
    total_weight = sum(o.weight for o in orders)
    best_cost = float('inf')
    best_mix = []
    
    # Simple Heuristic for Fleet Mix (Brute force small counts)
    ranges = [range(8) for _ in families] 
    if len(orders) > 60: ranges = [range(15) for _ in families] # Larger instances need more trucks

    # Fallback for speed on large combinations: 
    # If product space > 1000, switch to greedy
    if (len(ranges[0]) ** len(ranges)) > 5000:
         return sorted(families, key=lambda f: f.rental_cost/f.max_capacity) * 20

    for counts in itertools.product(*ranges):
        if sum(counts) == 0: continue
        
        cap = sum(c * f.max_capacity for c, f in zip(counts, families))
        cost = sum(c * f.rental_cost for c, f in zip(counts, families))
        
        if cap >= total_weight:
            if cost < best_cost:
                best_cost = cost
                best_mix = []
                for i, c in enumerate(counts):
                    best_mix.extend([families[i]] * c)
                
    best_mix.sort(key=lambda f: f.max_capacity, reverse=True)
    return best_mix

def generate_feasible_solution(fleet_mix, orders, depot, sort_by_window=True):
    """
    Generates a valid initial solution respecting Time Windows.
    Sorting by 'window_end' helps meet deadlines.
    """
    if sort_by_window:
        # Sort by deadline (Earliest Deadline First)
        todo = sorted(orders, key=lambda o: o.window_end)
    else:
        todo = list(orders)
        random.shuffle(todo)

    routes = [Route(fam, depot) for fam in fleet_mix]
    
    # Fill routes
    for order in todo:
        placed = False
        for route in routes:
            # Temporarily add check
            route.add_order(order)
            if route.is_feasible():
                placed = True
                break
            else:
                # Backtrack
                route.orders.pop()
                route.total_weight -= order.weight
        
        if not placed:
            # Need emergency truck
            new_route = Route(fleet_mix[-1], depot) # Use smallest/last family type
            new_route.add_order(order)
            if new_route.is_feasible():
                routes.append(new_route)
            else:
                # This is a critical failure (order impossible even with fresh truck?)
                # Could happen if travel time from depot > deadline
                # We add it anyway to avoid crash, but it will be infeasible.
                routes.append(new_route) 

    return [r for r in routes if len(r.orders) > 0]

def calculate_total_cost(solution):
    return sum(r.get_costs() for r in solution)

def save_solution(solution, filename):
    max_len = 0
    if solution:
        max_len = max(len(r.orders) for r in solution)
    
    header = ['family'] + [f'order_{i+1}' for i in range(max_len)]
    
    with open(filename, 'w') as f:
        f.write(','.join(header) + '\n')
        for r in solution:
            row = [str(r.family.id)]
            row.extend([str(o.id) for o in r.orders])
            row.extend([''] * (max_len - len(r.orders)))
            f.write(','.join(row) + '\n')

# --- OPERATORS WITH CHECKS ---

def solve_tsp_2opt(route, max_no_improve=5):
    best_route_orders = list(route.orders)
    best_cost = route.get_costs()
    
    no_improve = 0
    while no_improve < max_no_improve:
        improved = False
        for i in range(len(best_route_orders) - 1):
            for j in range(i + 1, len(best_route_orders)):
                # 2-Opt Swap
                new_seq = best_route_orders[:i] + best_route_orders[i:j+1][::-1] + best_route_orders[j+1:]
                
                # Update route
                original_orders = route.orders
                route.orders = new_seq
                
                # Check Validity AND Improvement
                if route.is_feasible():
                    new_cost = route.get_costs()
                    if new_cost < best_cost - 0.01:
                        best_cost = new_cost
                        best_route_orders = new_seq
                        improved = True
                        no_improve = 0
                        break # Apply move
                
                # Revert if failed
                route.orders = original_orders
                
            if improved: break
        if not improved: no_improve += 1
            
    route.orders = best_route_orders
    return route

def attempt_relocate(solution):
    if len(solution) < 2: return solution, False
    
    # Deep Copy logic (manual for speed)
    new_sol = [Route(r.family, r.depot) for r in solution]
    for src, dst in zip(solution, new_sol):
        dst.orders = list(src.orders); dst.total_weight = src.total_weight

    # Pick random source
    r_src = new_sol[random.randrange(len(new_sol))]
    if not r_src.orders: return solution, False
    
    # Pick random order
    o_idx = random.randrange(len(r_src.orders))
    order = r_src.orders.pop(o_idx)
    r_src.total_weight -= order.weight
    
    # Try insertion
    for _ in range(10): # Try more targets due to constraints
        r_dst = new_sol[random.randrange(len(new_sol))]
        if r_dst != r_src:
            # Try all positions in dest route for feasibility
            for insert_i in range(len(r_dst.orders) + 1):
                r_dst.orders.insert(insert_i, order)
                r_dst.total_weight += order.weight
                
                if r_dst.is_feasible():
                    return new_sol, True
                
                # Backtrack
                r_dst.orders.pop(insert_i)
                r_dst.total_weight -= order.weight
                
    return solution, False

def attempt_swap(solution):
    if len(solution) < 2: return solution, False
    new_sol = [Route(r.family, r.depot) for r in solution]
    for src, dst in zip(solution, new_sol):
        dst.orders = list(src.orders); dst.total_weight = src.total_weight

    idxs = random.sample(range(len(new_sol)), 2)
    r1, r2 = new_sol[idxs[0]], new_sol[idxs[1]]
    if not r1.orders or not r2.orders: return solution, False

    i1, i2 = random.randrange(len(r1.orders)), random.randrange(len(r2.orders))
    o1, o2 = r1.orders[i1], r2.orders[i2]
    
    # Swap
    r1.orders[i1] = o2; r1.total_weight += (o2.weight - o1.weight)
    r2.orders[i2] = o1; r2.total_weight += (o1.weight - o2.weight)
    
    if r1.is_feasible() and r2.is_feasible():
        return new_sol, True
        
    return solution, False

def run_optimization(initial_solution, output_file, max_iter=2000, best_global_cost=float('inf')):
    current_sol = [Route(r.family, r.depot) for r in initial_solution]
    for src, dst in zip(initial_solution, current_sol):
        dst.orders = list(src.orders); dst.total_weight = src.total_weight
    
    current_cost = calculate_total_cost(current_sol)
    best_cost = current_cost
    best_sol = current_sol # Only deep copy when saving
    
    T = current_cost * 0.1
    alpha = 0.99
    
    for i in range(1, max_iter + 1):
        move_made = False
        candidate_sol = current_sol
        
        # Operators
        if len(current_sol) > 1 and random.random() < 0.7:
             if random.random() < 0.5:
                 candidate_sol, move_made = attempt_relocate(current_sol)
             else:
                 candidate_sol, move_made = attempt_swap(current_sol)
        else:
            # Intra-route
            candidate_sol = [Route(r.family, r.depot) for r in current_sol]
            for src, dst in zip(current_sol, candidate_sol):
                dst.orders = list(src.orders); dst.total_weight = src.total_weight
            
            if candidate_sol:
                ridx = random.randrange(len(candidate_sol))
                solve_tsp_2opt(candidate_sol[ridx])
                move_made = True
        
        if not move_made: continue
        
        # Cleanup empty
        candidate_sol = [r for r in candidate_sol if len(r.orders) > 0]
        cand_cost = calculate_total_cost(candidate_sol)
        delta = cand_cost - current_cost
        
        if delta < 0 or random.random() < math.exp(-delta / max(T, 0.001)):
            current_sol = candidate_sol
            current_cost = cand_cost
            if current_cost < best_cost:
                best_cost = current_cost
                # Deep copy for best sol
                best_sol = [Route(r.family, r.depot) for r in current_sol]
                for src, dst in zip(current_sol, best_sol):
                    dst.orders = list(src.orders); dst.total_weight = src.total_weight
                
                if best_cost < best_global_cost:
                    best_global_cost = best_cost
                    # print(f"    *** NEW VALID RECORD: {best_cost:.2f} ***")
                    save_solution(best_sol, output_file)
        
        T *= alpha
        
    return best_sol, best_global_cost

# --- MAIN ---

def main():
    print("=== CALIFRAIS SOLVER V11: FEASIBILITY FIRST ===")
    
    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        out_name = f"solution_{idx:02d}.csv"
        print(f"\n>>> Solving {inst_name} ...")
        
        families, orders, depot = load_instance_data(inst_name)
        if not families: continue
        
        best_fleet = solve_best_fleet_mix(families, orders)
        global_best_cost = float('inf')
        
        for run in range(1, NUM_RUNS_PER_INSTANCE + 1):
            use_sort = (run == 1)
            init_sol = generate_feasible_solution(best_fleet, orders, depot, sort_by_window=use_sort)
            
            final_sol, new_rec = run_optimization(init_sol, out_name, MAX_ITERATIONS, global_best_cost)
            
            if new_rec < global_best_cost: global_best_cost = new_rec
            print(f"    Run {run}: {calculate_total_cost(final_sol):.2f}")
            
        print(f"--- Best Valid Cost: {global_best_cost:.2f} ---")

if __name__ == "__main__":
    main()