import pandas as pd
import numpy as np
import math
import random
import time
import sys
import os

# --- CONFIGURATION ---
INSTANCE_FILE = 'instance_01.csv'  # Change to instance_01.csv, instance_02.csv etc.
VEHICLES_FILE = 'vehicles.csv'
OUTPUT_FILE = 'solution_01.csv'
MAX_ITERATIONS = 2000
LOG_INTERVAL = 50 

# --- CONSTANTS ---
RHO = 6.371e6  # Earth radius in meters 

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
        self.weight = float(row['order_weight'])
        
        # Projection to meters relative to depot 
        # x = rho * cos(phi_0) * (lambda - lambda_0) -> simplified as absolute projection
        self.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(self.lon)
        self.y = RHO * math.radians(self.lat)

class Route:
    def __init__(self, family):
        self.family = family
        self.orders = []
        self.total_weight = 0.0

    def add_order(self, order):
        self.orders.append(order)
        self.total_weight += order.weight

    def can_fit(self, order):
        # Capacity Constraint 
        return self.total_weight + order.weight <= self.family.max_capacity

    def get_costs(self, depot):
        # 1. Rental Cost 
        cost_rental = self.family.rental_cost
        
        # 2. Fuel Cost (Manhattan Distance) 
        # Sequence: Depot -> O1 -> O2 ... -> On -> Depot
        # "pushes towards fewer or shorter routes"
        points = [depot] + self.orders + [depot]
        dist_manhattan = 0.0
        for k in range(len(points) - 1):
            dx = abs(points[k].x - points[k+1].x)
            dy = abs(points[k].y - points[k+1].y)
            dist_manhattan += (dx + dy)
        cost_fuel = self.family.fuel_cost * dist_manhattan

        # 3. Radius Cost (Euclidean Diameter) 
        # "1/2 * max Euclidean distance between any two orders in the route"
        max_diam = 0.0
        if len(self.orders) > 1:
            # Check pairwise (excluding depot)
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

# --- SOLVER LOGIC ---

def load_data():
    print(f"Loading {VEHICLES_FILE} and {INSTANCE_FILE}...")
    v_df = pd.read_csv(VEHICLES_FILE)
    families = [VehicleFamily(row) for _, row in v_df.iterrows()]
    
    i_df = pd.read_csv(INSTANCE_FILE)
    depot_row = i_df.iloc[0]
    depot_lat = depot_row['latitude']
    
    # Depot is treated as a specialized Order (ID 0) for distance calcs
    depot = Order(depot_row, depot_lat)
    # Recalculate depot projection to be consistent with orders
    depot.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(depot.lon)
    depot.y = RHO * math.radians(depot.lat)
    
    orders = []
    for _, row in i_df.iloc[1:].iterrows():
        orders.append(Order(row, depot_lat))
        
    return families, orders, depot

def generate_greedy_solution(family, orders, sort_orders=True):
    """
    Generates a solution using First Fit Decreasing.
    CRITICAL: Sorts by weight to optimize bin packing (minimize rental costs).
    """
    if sort_orders:
        # Heaviest first = better packing = fewer trucks 
        todo = sorted(orders, key=lambda o: o.weight, reverse=True)
    else:
        todo = list(orders)
        random.shuffle(todo)

    routes = []
    for order in todo:
        placed = False
        for route in routes:
            if route.can_fit(order):
                route.add_order(order)
                placed = True
                break
        
        if not placed:
            new_route = Route(family)
            new_route.add_order(order)
            routes.append(new_route)
            
    return routes

def calculate_total_cost(solution, depot):
    # Total Objective Function 
    return sum(r.get_costs(depot) for r in solution)

def save_solution(solution, filename):
    max_len = 0
    if solution:
        max_len = max(len(r.orders) for r in solution)
    
    # Header format 
    header = ['family'] + [f'order_{i+1}' for i in range(max_len)]
    
    print(f"Saving solution to {filename}...")
    with open(filename, 'w') as f:
        f.write(','.join(header) + '\n')
        for r in solution:
            row = [str(r.family.id)]
            row.extend([str(o.id) for o in r.orders])
            # Trailing empty columns required 
            row.extend([''] * (max_len - len(r.orders)))
            f.write(','.join(row) + '\n')

# --- OPTIMIZATION SUB-ROUTINES ---

# --- ADVANCED OPTIMIZATION (v6) ---

def attempt_relocate(solution, depot):
    """
    Operator: RELOCATE
    Moves a random customer from one route to another.
    Good for: Load balancing, reducing Radius cost by moving outliers.
    """
    if len(solution) < 2: return solution, False
    
    # Copy solution structure
    new_sol = [Route(r.family) for r in solution]
    for src, dst in zip(solution, new_sol):
        dst.orders = list(src.orders)
        dst.total_weight = src.total_weight

    # Pick Source Route and Order
    r_src_idx = random.randrange(len(new_sol))
    r_src = new_sol[r_src_idx]
    if not r_src.orders: return solution, False
    
    o_idx = random.randrange(len(r_src.orders))
    order = r_src.orders.pop(o_idx)
    r_src.total_weight -= order.weight
    
    # Pick Target Route
    # Try multiple random targets to find a valid one
    for _ in range(5): # try 5 times
        r_dst_idx = random.randrange(len(new_sol))
        if r_src_idx == r_dst_idx: continue
        
        r_dst = new_sol[r_dst_idx]
        if r_dst.can_fit(order):
            # Insert at best position (simple greedy or random)
            # Random position is okay for SA, 2-opt will fix sequence later
            ins_pos = random.randint(0, len(r_dst.orders))
            r_dst.orders.insert(ins_pos, order)
            r_dst.total_weight += order.weight
            return new_sol, True

    return solution, False # Failed to find valid move

def attempt_swap(solution, depot):
    """
    Operator: SWAP
    Exchanges two customers between different routes.
    Good for: Untangling crossing routes without changing vehicle counts.
    """
    if len(solution) < 2: return solution, False

    new_sol = [Route(r.family) for r in solution]
    for src, dst in zip(solution, new_sol):
        dst.orders = list(src.orders)
        dst.total_weight = src.total_weight

    # Pick two distinct routes
    idxs = random.sample(range(len(new_sol)), 2)
    r1 = new_sol[idxs[0]]
    r2 = new_sol[idxs[1]]
    
    if not r1.orders or not r2.orders: return solution, False

    # Pick one order from each
    i1 = random.randrange(len(r1.orders))
    i2 = random.randrange(len(r2.orders))
    
    o1 = r1.orders[i1]
    o2 = r2.orders[i2]
    
    # Check Capacity constraints
    # r1 loses o1, gains o2
    if r1.total_weight - o1.weight + o2.weight > r1.family.max_capacity: return solution, False
    # r2 loses o2, gains o1
    if r2.total_weight - o2.weight + o1.weight > r2.family.max_capacity: return solution, False
    
    # Perform Swap
    r1.orders[i1] = o2
    r1.total_weight = r1.total_weight - o1.weight + o2.weight
    
    r2.orders[i2] = o1
    r2.total_weight = r2.total_weight - o2.weight + o1.weight
    
    return new_sol, True

def run_optimization(initial_solution, depot, max_iter=2000):
    # Initialize
    current_sol = [Route(r.family) for r in initial_solution]
    for src, dst in zip(initial_solution, current_sol):
        dst.orders = list(src.orders)
        dst.total_weight = src.total_weight
    
    best_sol = [Route(r.family) for r in current_sol]
    for src, dst in zip(current_sol, best_sol):
        dst.orders = list(src.orders)
    
    current_cost = calculate_total_cost(current_sol, depot)
    best_cost = current_cost
    
    # SA Parameters
    T_start = current_cost * 0.1 # Start temp at 10% of cost
    T_end = 1.0                  # End temp
    alpha = 0.995                # Cooling rate
    T = T_start
    
    print(f"Starting SA Optimization (T={T:.1f})...")
    start_time = time.time()
    
    for i in range(1, max_iter + 1):
        improved = False
        
        # 1. Select Operator Probabilistically
        # Relocate (40%), Swap (40%), Intra-2Opt (20%)
        rand = random.random()
        candidate_sol = current_sol
        move_made = False
        
        if rand < 0.4:
            candidate_sol, move_made = attempt_relocate(current_sol, depot)
        elif rand < 0.8:
            candidate_sol, move_made = attempt_swap(current_sol, depot)
        else:
            # Intra-Route 2-Opt (In-place modification, so we copy first)
            candidate_sol = [Route(r.family) for r in current_sol]
            for src, dst in zip(current_sol, candidate_sol):
                dst.orders = list(src.orders)
                dst.total_weight = src.total_weight
            
            if candidate_sol:
                r_idx = random.randrange(len(candidate_sol))
                solve_tsp_2opt(candidate_sol[r_idx], depot, max_no_improve=5)
                move_made = True

        if not move_made: continue

        # 2. Filter Empty Routes (cleanup)
        candidate_sol = [r for r in candidate_sol if len(r.orders) > 0]
        
        # 3. Evaluate
        candidate_cost = calculate_total_cost(candidate_sol, depot)
        delta = candidate_cost - current_cost
        
        # 4. Acceptance Criteria (Metropolis-Hastings)
        accept = False
        if delta < 0:
            accept = True
            if candidate_cost < best_cost:
                best_cost = candidate_cost
                best_sol = candidate_sol
                improved = True
        else:
            # Probability = e^(-delta / T)
            if random.random() < math.exp(-delta / T):
                accept = True
        
        if accept:
            current_sol = candidate_sol
            current_cost = candidate_cost

        # 5. Cooling
        T = max(T_end, T * alpha)
        
        # Logging
        if i % LOG_INTERVAL == 0:
            status = "*NEW BEST*" if improved else ""
            print(f"Iter {i:4d} | Best: {best_cost:.2f} | Curr: {current_cost:.2f} | T: {T:.1f} {status}")

    elapsed = time.time() - start_time
    print(f"Optimization finished in {elapsed:.1f}s")
    return best_sol

# --- MAIN ---

def main():
    families, orders, depot = load_data()
    
    print("\n--- PHASE 1: QUALIFIERS (Finding Best Vehicle) ---")
    best_family = None
    best_qualifier_score = float('inf')
    
    for fam in families:
        # Generate greedy solution with SORTED weights (First Fit Decreasing)
        sol = generate_greedy_solution(fam, orders, sort_orders=True)
        cost = calculate_total_cost(sol, depot)
        print(f"[Qualifier] Family {fam.id} \t-> Vehicles: {len(sol)} | Cost: {cost:.2f}")
        
        if cost < best_qualifier_score:
            best_qualifier_score = cost
            best_family = fam

    print(f"\n>> WINNER: Family {best_family.id} (Base Cost {best_qualifier_score:.2f})")
    
    # Generate baseline for that family
    initial_solution = generate_greedy_solution(best_family, orders, sort_orders=True)
    
    print("\n--- PHASE 2: OPTIMIZATION ---")
    final_solution = run_optimization(initial_solution, depot, max_iter=MAX_ITERATIONS)
    
    print(f"\nFinal Best Cost: {calculate_total_cost(final_solution, depot):.2f}")
    save_solution(final_solution, OUTPUT_FILE)

if __name__ == "__main__":
    main()