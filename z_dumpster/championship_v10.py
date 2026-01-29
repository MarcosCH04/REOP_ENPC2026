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
# Range of instances to solve (e.g., 3 to 10)
INSTANCE_RANGE = range(3, 11) 
NUM_RUNS_PER_INSTANCE = 10     # Keep high for best results, lower to 5 for speed
MAX_ITERATIONS = 4000          # Iterations per run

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
        self.weight = float(row['order_weight'])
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
        return self.total_weight + order.weight <= self.family.max_capacity

    def get_costs(self, depot):
        cost_rental = self.family.rental_cost
        
        points = [depot] + self.orders + [depot]
        dist_manhattan = 0.0
        for k in range(len(points) - 1):
            dx = abs(points[k].x - points[k+1].x)
            dy = abs(points[k].y - points[k+1].y)
            dist_manhattan += (dx + dy)
        cost_fuel = self.family.fuel_cost * dist_manhattan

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
    
    # Heuristic: limit max trucks to reasonable number (e.g. 15 for large instances)
    # Full brute force might be slow for N=15. 
    # For small instances 01-10, it's manageable or we use a greedy approx.
    # Given N < 100 orders, fleets are small (<10 trucks).
    
    # We use a randomized greedy + local search for fleet mix if brute force is too slow
    # But for robustness here, we stick to the v10 logic (works for small N)
    # If it hangs on large instances, we switch to simple greedy.
    
    # Simplified approach for speed:
    # Just try combinations up to 8 vehicles total (should cover most)
    ranges = [range(7) for _ in families] 
    
    # If total orders > 50, reduce range to avoid freeze
    if len(orders) > 50:
        ranges = [range(10) for _ in families] # Wait, product space too big.
        # Fallback: Just sort families by cost/kg and fill greedy
        return sorted(families, key=lambda f: f.rental_cost/f.max_capacity) * 20 

    for counts in itertools.product(*ranges):
        if sum(counts) == 0: continue
        
        current_capacity = 0
        current_cost = 0
        current_mix = []
        
        for i, count in enumerate(counts):
            fam = families[i]
            current_capacity += count * fam.max_capacity
            current_cost += count * fam.rental_cost
            for _ in range(count):
                current_mix.append(fam)
        
        if current_capacity >= total_weight:
            if current_cost < best_cost:
                best_cost = current_cost
                best_mix = current_mix
                
    best_mix.sort(key=lambda f: f.max_capacity, reverse=True)
    return best_mix

def generate_heterogeneous_solution(fleet_mix, orders, sort_orders=True):
    if sort_orders:
        todo = sorted(orders, key=lambda o: o.weight, reverse=True)
    else:
        todo = list(orders)
        random.shuffle(todo)

    # Use only provided fleet
    routes = [Route(fam) for fam in fleet_mix]
    
    # Greedy Insert
    for order in todo:
        placed = False
        for route in routes:
            if route.can_fit(order):
                route.add_order(order)
                placed = True
                break
        
        if not placed:
            # Fleet mix insufficient (packing inefficiency), add emergency truck
            new_route = Route(fleet_mix[-1]) 
            new_route.add_order(order)
            routes.append(new_route)

    return [r for r in routes if len(r.orders) > 0]

def calculate_total_cost(solution, depot):
    return sum(r.get_costs(depot) for r in solution)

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

# --- OPTIMIZATION OPERATORS ---

def solve_tsp_3opt(route, depot, max_no_improve=5):
    n = len(route.orders)
    if n > 50: return solve_tsp_2opt(route, depot)
    if n < 4: return route 

    best_route = list(route.orders)
    best_cost = route.get_costs(depot)
    no_improve = 0
    while no_improve < max_no_improve:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                for k in range(j + 1, n + 1):
                    A = best_route[:i+1]
                    B = best_route[i+1:j+1]
                    C = best_route[j+1:k+1]
                    D = best_route[k+1:]
                    cand = A + C + B + D # Swap Block
                    
                    route.orders = cand
                    new_cost = route.get_costs(depot)
                    if new_cost < best_cost - 0.001:
                        best_cost = new_cost
                        best_route = cand
                        improved = True
                        no_improve = 0
                        break
                    
                    # Try one more variation (Reverse Swap)
                    cand2 = A + C + B[::-1] + D
                    route.orders = cand2
                    new_cost = route.get_costs(depot)
                    if new_cost < best_cost - 0.001:
                        best_cost = new_cost
                        best_route = cand2
                        improved = True
                        no_improve = 0
                        break
                        
            if improved: break
        if not improved: no_improve += 1
    route.orders = best_route
    return route

def solve_tsp_2opt(route, depot, max_no_improve=10):
    best_route = list(route.orders)
    best_cost = route.get_costs(depot)
    no_improve = 0
    while no_improve < max_no_improve:
        improved = False
        for i in range(len(best_route) - 1):
            for j in range(i + 1, len(best_route)):
                new_seq = best_route[:i] + best_route[i:j+1][::-1] + best_route[j+1:]
                route.orders = new_seq
                new_cost = route.get_costs(depot)
                if new_cost < best_cost - 0.01:
                    best_cost = new_cost
                    best_route = new_seq
                    improved = True
                    no_improve = 0
                    break 
            if improved: break
        if not improved: no_improve += 1
    route.orders = best_route
    return route

def perturb_route(route):
    if len(route.orders) < 2: return
    idx1, idx2 = random.sample(range(len(route.orders)), 2)
    route.orders[idx1], route.orders[idx2] = route.orders[idx2], route.orders[idx1]

def attempt_relocate(solution, depot):
    if len(solution) < 2: return solution, False
    new_sol = [Route(r.family) for r in solution]
    for src, dst in zip(solution, new_sol):
        dst.orders = list(src.orders); dst.total_weight = src.total_weight

    r_src = new_sol[random.randrange(len(new_sol))]
    if not r_src.orders: return solution, False
    
    order = r_src.orders.pop(random.randrange(len(r_src.orders)))
    r_src.total_weight -= order.weight
    
    for _ in range(5): 
        r_dst = new_sol[random.randrange(len(new_sol))]
        if r_dst != r_src and r_dst.can_fit(order):
            r_dst.orders.insert(random.randint(0, len(r_dst.orders)), order)
            r_dst.total_weight += order.weight
            return new_sol, True
    return solution, False

def attempt_swap(solution, depot):
    if len(solution) < 2: return solution, False
    new_sol = [Route(r.family) for r in solution]
    for src, dst in zip(solution, new_sol):
        dst.orders = list(src.orders); dst.total_weight = src.total_weight

    idxs = random.sample(range(len(new_sol)), 2)
    r1, r2 = new_sol[idxs[0]], new_sol[idxs[1]]
    if not r1.orders or not r2.orders: return solution, False

    i1, i2 = random.randrange(len(r1.orders)), random.randrange(len(r2.orders))
    o1, o2 = r1.orders[i1], r2.orders[i2]
    
    if (r1.total_weight - o1.weight + o2.weight <= r1.family.max_capacity and
        r2.total_weight - o2.weight + o1.weight <= r2.family.max_capacity):
        r1.orders[i1] = o2; r1.total_weight += (o2.weight - o1.weight)
        r2.orders[i2] = o1; r2.total_weight += (o1.weight - o2.weight)
        return new_sol, True
    return solution, False

def run_optimization(initial_solution, depot, output_file, max_iter=2000, best_global_cost=float('inf')):
    current_sol = [Route(r.family) for r in initial_solution]
    for src, dst in zip(initial_solution, current_sol):
        dst.orders = list(src.orders); dst.total_weight = src.total_weight
    
    best_sol = [Route(r.family) for r in current_sol]
    for src, dst in zip(current_sol, best_sol): dst.orders = list(src.orders)
    
    current_cost = calculate_total_cost(current_sol, depot)
    best_cost = current_cost
    
    T = current_cost * 0.2
    alpha = 0.985
    PATIENCE = 500
    iters_since_improve = 0
    
    for i in range(1, max_iter + 1):
        candidate_sol = current_sol
        move_made = False
        
        if len(current_sol) == 1:
            candidate_sol = [Route(r.family) for r in current_sol]
            for src, dst in zip(current_sol, candidate_sol):
                dst.orders = list(src.orders); dst.total_weight = src.total_weight
            
            perturb_route(candidate_sol[0]) 
            if random.random() < 0.1:
                solve_tsp_3opt(candidate_sol[0], depot, max_no_improve=3)
            else:
                solve_tsp_2opt(candidate_sol[0], depot, max_no_improve=5)
            move_made = True
        else:
            rand = random.random()
            if rand < 0.4:
                candidate_sol, move_made = attempt_relocate(current_sol, depot)
            elif rand < 0.8:
                candidate_sol, move_made = attempt_swap(current_sol, depot)
            else:
                candidate_sol = [Route(r.family) for r in current_sol]
                for src, dst in zip(current_sol, candidate_sol):
                    dst.orders = list(src.orders); dst.total_weight = src.total_weight
                if candidate_sol:
                    r_idx = random.randrange(len(candidate_sol))
                    perturb_route(candidate_sol[r_idx])
                    solve_tsp_2opt(candidate_sol[r_idx], depot, max_no_improve=5)
                    move_made = True

        if not move_made: continue
        candidate_sol = [r for r in candidate_sol if len(r.orders) > 0]
        
        cand_cost = calculate_total_cost(candidate_sol, depot)
        delta = cand_cost - current_cost
        
        if delta < 0 or random.random() < math.exp(-delta / max(T, 0.001)):
            current_sol = candidate_sol
            current_cost = cand_cost
            if current_cost < best_cost:
                best_cost = current_cost
                best_sol = current_sol
                iters_since_improve = 0
                
                if best_cost < best_global_cost:
                    best_global_cost = best_cost
                    # print(f"    *** RECORD: {best_cost:.2f} ***")
                    save_solution(best_sol, output_file)
            else:
                iters_since_improve += 1
        else:
            iters_since_improve += 1
        
        T *= alpha
        if iters_since_improve >= PATIENCE: break
        
    return best_sol, best_global_cost

# --- MAIN LOOP ---

def main():
    print("\n=============================================")
    print("   CALIFRAIS CHAMPIONSHIP SOLVER (V10)   ")
    print("=============================================")
    
    summary = []

    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        out_name = f"solution_{idx:02d}.csv"
        
        print(f"\n>>> PROCESSING {inst_name} ...")
        
        families, orders, depot = load_instance_data(inst_name)
        
        if families is None:
            print(f"Skipping {inst_name} (File not found)")
            continue
            
        start_time = time.time()
        
        # 1. Fleet Mix
        best_fleet = solve_best_fleet_mix(families, orders)
        
        # 2. Optimization
        global_best_cost = float('inf')
        
        for run in range(1, NUM_RUNS_PER_INSTANCE + 1):
            use_sort = (run == 1)
            init_sol = generate_heterogeneous_solution(best_fleet, orders, sort_orders=use_sort)
            
            final_sol, new_rec = run_optimization(init_sol, depot, out_name, 
                                                 max_iter=MAX_ITERATIONS, 
                                                 best_global_cost=global_best_cost)
            
            if new_rec < global_best_cost:
                global_best_cost = new_rec
                
            print(f"    Run {run}/{NUM_RUNS_PER_INSTANCE}: {calculate_total_cost(final_sol, depot):.2f}")

        elapsed = time.time() - start_time
        print(f"--- Finished {inst_name} in {elapsed:.1f}s | Best: {global_best_cost:.2f} ---")
        
        summary.append({
            "Instance": inst_name,
            "Cost": global_best_cost,
            "Time (s)": round(elapsed, 1)
        })

    print("\n\n================ FINAL REPORT ================")
    print(f"{'Instance':<20} | {'Cost':<10} | {'Time (s)':<10}")
    print("-" * 46)
    for res in summary:
        print(f"{res['Instance']:<20} | {res['Cost']:<10.2f} | {res['Time (s)']:<10}")
    print("==============================================")

if __name__ == "__main__":
    main()