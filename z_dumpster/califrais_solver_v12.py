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
INSTANCE_RANGE = range(1, 11)
NUM_RUNS_PER_INSTANCE = 5      # Reduced to 5 for debugging speed (increase later)
MAX_ITERATIONS = 3000          # Enough to see convergence
LOG_INTERVAL = 1             # Print status every 100 iterations

# --- CONSTANTS ---
RHO = 6.371e6
OMEGA = 2 * math.pi / 86400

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
        
        # [cite_start]Fourier Coefficients [cite: 128-135]
        self.alpha = [
            float(row['fourier_cos_0']), float(row['fourier_cos_1']),
            float(row['fourier_cos_2']), float(row['fourier_cos_3'])
        ]
        self.beta = [
            float(row['fourier_sin_0']), float(row['fourier_sin_1']),
            float(row['fourier_sin_2']), float(row['fourier_sin_3'])
        ]

    def get_traffic_factor(self, t):
        """[cite_start]Calculates gamma_f(t) [cite: 67]"""
        gamma = 0.0
        for n in range(4):
            term = n * OMEGA * t
            gamma += self.alpha[n] * math.cos(term) + self.beta[n] * math.sin(term)
        return max(0.1, gamma)

class Order:
    def __init__(self, row, depot_lat):
        self.id = int(row['id'])
        self.lat = float(row['latitude'])
        self.lon = float(row['longitude'])
        self.weight = float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0
        
        # [cite_start]Time Windows [cite: 143-145]
        self.window_start = float(row['window_start']) if pd.notna(row['window_start']) else 0.0
        self.window_end = float(row['window_end']) if pd.notna(row['window_end']) else 86400.0 * 2
        self.duration = float(row['delivery_duration']) if pd.notna(row['delivery_duration']) else 0.0
        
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

    def calculate_metrics(self):
        """
        Calculates exact costs and checks time feasibility using Fourier physics.
        Returns: (is_feasible, total_cost)
        """
        # [cite_start]1. Capacity Check [cite: 86]
        if self.total_weight > self.family.max_capacity:
            return False, float('inf')

        current_time = 0.0 
        current_loc = self.depot
        total_manhattan = 0.0
        coords = []
        
        for order in self.orders:
            # Distance
            dx = abs(current_loc.x - order.x)
            dy = abs(current_loc.y - order.y)
            dist = dx + dy
            total_manhattan += dist
            
            # [cite_start]Physics: Reference Time + Traffic Scaling [cite: 61-63]
            ref_time = (dist / self.family.speed) + self.family.parking_time
            gamma = self.family.get_traffic_factor(current_time)
            travel_time = ref_time * gamma
            
            arrival_time = current_time + travel_time
            
            # [cite_start]Window Check [cite: 99]
            if arrival_time > order.window_end:
                return False, float('inf')
            
            # Wait if early
            start_service = max(arrival_time, order.window_start)
            
            # [cite_start]Depart [cite: 90]
            current_time = start_service + order.duration
            current_loc = order
            coords.append((order.x, order.y))
            
        # Return to depot cost (assuming valid return)
        dx = abs(current_loc.x - self.depot.x)
        dy = abs(current_loc.y - self.depot.y)
        total_manhattan += (dx + dy)
        
        c_rental = self.family.rental_cost
        c_fuel = self.family.fuel_cost * total_manhattan
        
        c_radius = 0.0
        if len(coords) > 1:
            max_diam = 0.0
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    d_sq = (coords[i][0]-coords[j][0])**2 + (coords[i][1]-coords[j][1])**2
                    max_diam = max(max_diam, math.sqrt(d_sq))
            c_radius = self.family.radius_cost * (0.5 * max_diam)
            
        return True, (c_rental + c_fuel + c_radius)

    def is_feasible(self):
        valid, _ = self.calculate_metrics()
        return valid

    def get_costs(self):
        _, cost = self.calculate_metrics()
        return cost

# --- HELPERS ---

def load_instance_data(instance_file):
    if not os.path.exists(instance_file): return None, None, None
    v_df = pd.read_csv(VEHICLES_FILE)
    families = [VehicleFamily(row) for _, row in v_df.iterrows()]
    i_df = pd.read_csv(instance_file)
    depot_row = i_df.iloc[0]
    depot_lat = depot_row['latitude']
    depot = Order(depot_row, depot_lat)
    depot.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(depot.lon)
    depot.y = RHO * math.radians(depot.lat)
    orders = [Order(row, depot_lat) for _, row in i_df.iloc[1:].iterrows()]
    return families, orders, depot

def solve_best_fleet_mix(families, orders):
    total_weight = sum(o.weight for o in orders)
    best_cost = float('inf')
    best_mix = []
    
    # Brute force fleet mix (limited range for speed)
    ranges = [range(8) for _ in families] 
    if len(orders) > 60: ranges = [range(15) for _ in families]
    
    limit = 8000
    c = 0
    for counts in itertools.product(*ranges):
        c += 1
        if c > limit: break
        if sum(counts) == 0: continue
        
        cap = sum(cnt * f.max_capacity for cnt, f in zip(counts, families))
        if cap >= total_weight:
            cost = sum(cnt * f.rental_cost for cnt, f in zip(counts, families))
            if cost < best_cost:
                best_cost = cost
                best_mix = []
                for i, cnt in enumerate(counts): best_mix.extend([families[i]] * cnt)
                
    if not best_mix: return sorted(families, key=lambda f: f.rental_cost/f.max_capacity) * 20
    best_mix.sort(key=lambda f: f.max_capacity, reverse=True)
    return best_mix

def generate_feasible_solution(fleet_mix, orders, depot, sort_by_window=True):
    if sort_by_window:
        todo = sorted(orders, key=lambda o: o.window_end)
    else:
        todo = list(orders)
        random.shuffle(todo)

    routes = [Route(fam, depot) for fam in fleet_mix]
    
    for order in todo:
        placed = False
        for route in routes:
            route.add_order(order)
            if route.is_feasible():
                placed = True
                break
            else:
                route.orders.pop()
                route.total_weight -= order.weight
        
        if not placed:
            new_route = Route(fleet_mix[-1], depot)
            new_route.add_order(order)
            routes.append(new_route)

    return [r for r in routes if len(r.orders) > 0]

def calculate_total_cost(solution):
    return sum(r.get_costs() for r in solution)

def save_solution(solution, filename):
    max_len = 0 if not solution else max(len(r.orders) for r in solution)
    header = ['family'] + [f'order_{i+1}' for i in range(max_len)]
    with open(filename, 'w') as f:
        f.write(','.join(header) + '\n')
        for r in solution:
            row = [str(r.family.id)]
            row.extend([str(o.id) for o in r.orders])
            row.extend([''] * (max_len - len(r.orders)))
            f.write(','.join(row) + '\n')

# --- OPERATORS ---

def solve_tsp_2opt(route, max_no_improve=5):
    best_orders = list(route.orders)
    best_cost = route.get_costs()
    no_imp = 0
    while no_imp < max_no_improve:
        improved = False
        for i in range(len(best_orders)-1):
            for j in range(i+1, len(best_orders)):
                new_seq = best_orders[:i] + best_orders[i:j+1][::-1] + best_orders[j+1:]
                orig = route.orders
                route.orders = new_seq
                
                valid, cost = route.calculate_metrics()
                if valid and cost < best_cost - 0.01:
                    best_cost = cost
                    best_orders = new_seq
                    improved = True
                    no_imp = 0
                    break
                route.orders = orig
            if improved: break
        if not improved: no_imp += 1
    route.orders = best_orders

def attempt_relocate(solution):
    if len(solution) < 2: return solution, False
    new_sol = [Route(r.family, r.depot) for r in solution]
    for s, d in zip(solution, new_sol): d.orders = list(s.orders); d.total_weight = s.total_weight
    
    src = new_sol[random.randrange(len(new_sol))]
    if not src.orders: return solution, False
    
    order = src.orders.pop(random.randrange(len(src.orders)))
    src.total_weight -= order.weight
    
    for _ in range(10): 
        dst = new_sol[random.randrange(len(new_sol))]
        if dst != src:
            for i in range(len(dst.orders)+1):
                dst.orders.insert(i, order)
                dst.total_weight += order.weight
                if dst.is_feasible(): return new_sol, True
                dst.orders.pop(i)
                dst.total_weight -= order.weight
    return solution, False

def attempt_swap(solution):
    if len(solution) < 2: return solution, False
    new_sol = [Route(r.family, r.depot) for r in solution]
    for s, d in zip(solution, new_sol): d.orders = list(s.orders); d.total_weight = s.total_weight

    idxs = random.sample(range(len(new_sol)), 2)
    r1, r2 = new_sol[idxs[0]], new_sol[idxs[1]]
    if not r1.orders or not r2.orders: return solution, False

    i1, i2 = random.randrange(len(r1.orders)), random.randrange(len(r2.orders))
    o1, o2 = r1.orders[i1], r2.orders[i2]
    
    r1.orders[i1] = o2; r1.total_weight += (o2.weight - o1.weight)
    r2.orders[i2] = o1; r2.total_weight += (o1.weight - o2.weight)
    
    if r1.is_feasible() and r2.is_feasible(): return new_sol, True
    return solution, False

# --- OPTIMIZATION LOOP WITH DEBUG PRINTS ---
def run_optimization(initial_solution, output_file, max_iter, global_best):
    # Deep copy init
    curr_sol = [Route(r.family, r.depot) for r in initial_solution]
    for s, d in zip(initial_solution, curr_sol): d.orders = list(s.orders); d.total_weight = s.total_weight
    
    curr_cost = calculate_total_cost(curr_sol)
    best_cost = curr_cost
    best_sol = curr_sol # Only deep copy when saving
    
    print(f"    [Start] Initial Cost: {curr_cost:.2f}")
    
    # Parameters
    T_start = curr_cost * 0.1
    T = T_start
    stagnation_counter = 0
    
    for i in range(1, max_iter + 1):
        moved = False
        cand_sol = curr_sol
        
        # --- STAGNATION LOGIC: FORCE KICK ---
        if stagnation_counter > 150:
            if i % LOG_INTERVAL == 0:
                print(f"    Iter {i:4d} | *** STAGNATION KICK ***")
            
            # Deep copy to ensure we don't mess up existing references if we reject (though here we force accept)
            cand_sol = [Route(r.family, r.depot) for r in curr_sol]
            for s, d in zip(curr_sol, cand_sol): d.orders = list(s.orders); d.total_weight = s.total_weight
            
            # Perform violent shuffle
            target_r = cand_sol[random.randrange(len(cand_sol))]
            if len(target_r.orders) > 2:
                start = random.randint(0, len(target_r.orders)-2)
                end = random.randint(start+1, len(target_r.orders))
                sub_seg = target_r.orders[start:end]
                random.shuffle(sub_seg)
                target_r.orders[start:end] = sub_seg
                
                # FORCE ACCEPTANCE OF BAD STATE
                curr_sol = cand_sol
                curr_cost = calculate_total_cost(curr_sol)
                
                # RE-HEAT: Give it enough temp to fix the mess
                T = T_start * 0.5 
                stagnation_counter = 0
                continue # Skip standard acceptance, we just forced a move
        
        # --- NORMAL OPERATORS ---
        elif len(curr_sol) > 1 and random.random() < 0.6:
             if random.random() < 0.5:
                 cand_sol, moved = attempt_relocate(curr_sol)
             else:
                 cand_sol, moved = attempt_swap(curr_sol)
        else:
            cand_sol = [Route(r.family, r.depot) for r in curr_sol]
            for s, d in zip(curr_sol, cand_sol): d.orders = list(s.orders); d.total_weight = s.total_weight
            if cand_sol:
                solve_tsp_2opt(cand_sol[random.randrange(len(cand_sol))])
                moved = True
        
        if not moved: continue
        
        # Cleanup
        cand_sol = [r for r in cand_sol if len(r.orders) > 0]
        c_cost = calculate_total_cost(cand_sol)
        
        if c_cost == float('inf'): continue # Infeasible
        
        delta = c_cost - curr_cost
        
        # Standard SA Acceptance
        if delta < 0 or random.random() < math.exp(-delta / max(T, 0.001)):
            curr_sol = cand_sol
            curr_cost = c_cost
            if curr_cost < best_cost:
                best_cost = curr_cost
                stagnation_counter = 0 # Reset on new record
                print(f"    Iter {i:4d} | *** NEW BEST: {best_cost:.2f} ***")
                
                if best_cost < global_best:
                    global_best = best_cost
                    print(f"        >>> SAVING TO DISK (Global Record: {global_best:.2f})")
                    tosave = [Route(r.family, r.depot) for r in curr_sol]
                    for s, d in zip(curr_sol, tosave): d.orders = list(s.orders)
                    save_solution(tosave, output_file)
            else:
                stagnation_counter += 1
        else:
            stagnation_counter += 1
        
        T *= 0.99
        
        if i % LOG_INTERVAL == 0:
            print(f"    Iter {i:4d} | Best: {best_cost:.2f} | Curr: {curr_cost:.2f} | T: {T:.2f}")

    return best_sol, global_best

def main():
    print("=== CALIFRAIS SOLVER V12 (DEBUG MODE) ===")
    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        out_name = f"solution_{idx:02d}.csv"
        print(f"\n==========================================")
        print(f"PROCESSING {inst_name}")
        print(f"==========================================")
        
        families, orders, depot = load_instance_data(inst_name)
        if not families: 
            print("File not found.")
            continue
        
        best_fleet = solve_best_fleet_mix(families, orders)
        g_best = float('inf')
        
        for run in range(1, NUM_RUNS_PER_INSTANCE + 1):
            print(f"\n--- Run {run}/{NUM_RUNS_PER_INSTANCE} ---")
            use_sort = (run == 1)
            init = generate_feasible_solution(best_fleet, orders, depot, sort_by_window=use_sort)
            
            # Check init feasibility
            init_cost = calculate_total_cost(init)
            if init_cost == float('inf'):
                print("    [Warning] Initial generation failed to find fully valid solution. Retrying...")
                continue
            
            final, g_best = run_optimization(init, out_name, MAX_ITERATIONS, g_best)
            print(f"    [End Run] Final Cost: {calculate_total_cost(final):.2f}")

if __name__ == "__main__":
    main()