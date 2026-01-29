import pandas as pd
import numpy as np
import math
import random
import time
import sys
import os
import copy

# --- CONFIGURATION ---
VEHICLES_FILE = 'vehicles.csv'
INSTANCE_RANGE = range(1, 11)
MAX_ITERATIONS = 40000 
OUTPUT_PREFIX = "solution"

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
        self.alpha = [float(row[f'fourier_cos_{i}']) for i in range(4)]
        self.beta = [float(row[f'fourier_sin_{i}']) for i in range(4)]

    def get_traffic_factor(self, t):
        term1 = OMEGA * t
        term2 = 2 * term1
        term3 = 3 * term1
        gamma = (self.alpha[0] +
                 self.alpha[1] * math.cos(term1) + self.beta[1] * math.sin(term1) +
                 self.alpha[2] * math.cos(term2) + self.beta[2] * math.sin(term2) +
                 self.alpha[3] * math.cos(term3) + self.beta[3] * math.sin(term3))
        return max(0.1, gamma)

class Order:
    def __init__(self, row, depot_lat):
        self.id = int(row['id'])
        self.lat = float(row['latitude'])
        self.lon = float(row['longitude'])
        self.weight = float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0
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
        self._cached_metrics = None 

    def add_order(self, order):
        self.orders.append(order)
        self.total_weight += order.weight
        self._cached_metrics = None

    def calculate_metrics(self):
        if self._cached_metrics is not None: return self._cached_metrics
        if self.total_weight > self.family.max_capacity:
            return (float('inf'), float('inf'))

        possible_starts = [0, 900, 1800, 2700, 3600]
        valid_found = False
        
        dists = []
        curr = self.depot
        for o in self.orders:
            d = abs(curr.x - o.x) + abs(curr.y - o.y)
            dists.append(d)
            curr = o
        dists.append(abs(curr.x - self.depot.x) + abs(curr.y - self.depot.y))
        total_dist_manhattan = sum(dists)
        
        for start_t in possible_starts:
            curr_t = start_t
            possible = True
            total_delay = 0.0
            
            for i, order in enumerate(self.orders):
                dist = dists[i]
                ref_time = (dist / self.family.speed) + self.family.parking_time
                gamma = self.family.get_traffic_factor(curr_t)
                travel = ref_time * gamma
                
                arrival = curr_t + travel
                if arrival > order.window_end:
                    total_delay += (arrival - order.window_end)
                    start_service = arrival
                else:
                    start_service = max(arrival, order.window_start)
                
                curr_t = start_service + order.duration
            
            if total_delay < 1.0:
                valid_found = True
                break
        
        # If no start time yields 0 delay, recalculate delay for t=0 for penalty
        if not valid_found:
            curr_t = 0.0
            total_delay = 0.0
            for i, order in enumerate(self.orders):
                dist = dists[i]
                ref_time = (dist / self.family.speed) + self.family.parking_time
                gamma = self.family.get_traffic_factor(curr_t)
                travel = ref_time * gamma
                arrival = curr_t + travel
                if arrival > order.window_end:
                    total_delay += (arrival - order.window_end)
                    start_service = arrival
                else:
                    start_service = max(arrival, order.window_start)
                curr_t = start_service + order.duration
        else:
            total_delay = 0.0

        c_rental = self.family.rental_cost
        c_fuel = self.family.fuel_cost * total_dist_manhattan
        c_radius = 0.0
        if len(self.orders) > 1:
            coords = [(o.x, o.y) for o in self.orders]
            max_diam = 0.0
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    dx = coords[i][0] - coords[j][0]
                    dy = coords[i][1] - coords[j][1]
                    d = math.sqrt(dx*dx + dy*dy)
                    if d > max_diam: max_diam = d
            c_radius = self.family.radius_cost * (0.5 * max_diam)
            
        base_cost = c_rental + c_fuel + c_radius
        self._cached_metrics = (base_cost, total_delay)
        return (base_cost, total_delay)

    def invalidate_cache(self):
        self._cached_metrics = None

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

def generate_safe_solution(families, orders, depot):
    """Start with a safe fleet (e.g. many trucks) to guarantee feasibility."""
    # Use many small/medium trucks to spread constraints
    # Heuristic: Total Weight / (0.5 * MaxCap) -> very loose packing
    avg_cap = sum(f.max_capacity for f in families) / len(families)
    total_w = sum(o.weight for o in orders)
    n_trucks = int(total_w / (avg_cap * 0.6)) + 2
    
    # Prefer fastest/cheapest fleet mix
    best_fam = min(families, key=lambda f: f.rental_cost / f.max_capacity)
    fleet = [best_fam] * n_trucks
    
    # Simple distribution
    routes = [Route(f, depot) for f in fleet]
    todo = sorted(orders, key=lambda o: o.window_end)
    
    for i, order in enumerate(todo):
        # Round robin
        r_idx = i % len(routes)
        routes[r_idx].add_order(order)
        
    return routes

def save_solution(solution, filename):
    valid_routes = [r for r in solution if len(r.orders) > 0]
    max_len = 0 if not valid_routes else max(len(r.orders) for r in valid_routes)
    header = ['family'] + [f'order_{i+1}' for i in range(max_len)]
    with open(filename, 'w') as f:
        f.write(','.join(header) + '\n')
        for r in valid_routes:
            row = [str(r.family.id)]
            row.extend([str(o.id) for o in r.orders])
            row.extend([''] * (max_len - len(r.orders)))
            f.write(','.join(row) + '\n')

def get_penalized_cost(solution, penalty_weight):
    total_base = 0.0
    total_delay = 0.0
    total_cap_overflow = 0.0
    
    for r in solution:
        if len(r.orders) == 0: continue
        if r.total_weight > r.family.max_capacity:
            total_cap_overflow += (r.total_weight - r.family.max_capacity)
        base, delay = r.calculate_metrics()
        total_base += base
        total_delay += delay
        
    cost = total_base + (total_delay * penalty_weight) + (total_cap_overflow * 10000.0)
    return cost, total_base, total_delay

# --- OPERATORS ---
def apply_move(solution, operator_type):
    valid_indices = [i for i, r in enumerate(solution) if len(r.orders) > 0]
    if not valid_indices: return False, None
    
    r1_idx = random.choice(valid_indices)
    r1 = solution[r1_idx]
    
    if operator_type == '2opt':
        if len(r1.orders) < 3: return False, None
        i = random.randint(0, len(r1.orders)-2)
        j = random.randint(i+1, len(r1.orders))
        backup = list(r1.orders)
        r1.orders[i:j] = reversed(r1.orders[i:j])
        r1.invalidate_cache()
        return True, ('2opt', r1, backup)
    elif operator_type == 'relocate':
        if not r1.orders: return False, None
        # Target any route (including empty ones to utilize fleet if needed, but we prefer downsizing)
        r2_idx = random.randint(0, len(solution)-1)
        r2 = solution[r2_idx]
        o_idx = random.randrange(len(r1.orders))
        order = r1.orders[o_idx]
        if r1 != r2 and r2.total_weight + order.weight > r2.family.max_capacity: return False, None
        r1.orders.pop(o_idx)
        r1.total_weight -= order.weight
        r1.invalidate_cache()
        ins_idx = random.randint(0, len(r2.orders))
        r2.orders.insert(ins_idx, order)
        r2.total_weight += order.weight
        r2.invalidate_cache()
        return True, ('relocate', r1, r2, o_idx, ins_idx, order)
    elif operator_type == 'swap':
        r2_idx = random.choice(valid_indices)
        r2 = solution[r2_idx]
        if not r1.orders or not r2.orders: return False, None
        i1 = random.randrange(len(r1.orders))
        i2 = random.randrange(len(r2.orders))
        o1, o2 = r1.orders[i1], r2.orders[i2]
        if r1 != r2:
            if r1.total_weight - o1.weight + o2.weight > r1.family.max_capacity: return False, None
            if r2.total_weight - o2.weight + o1.weight > r2.family.max_capacity: return False, None
        r1.orders[i1] = o2; r1.total_weight += (o2.weight - o1.weight); r1.invalidate_cache()
        r2.orders[i2] = o1; r2.total_weight += (o1.weight - o2.weight); r2.invalidate_cache()
        return True, ('swap', r1, r2, i1, i2, o1, o2)
    elif operator_type == 'or_opt':
        n = len(r1.orders)
        if n < 4: return False, None
        seg_len = random.choice([2, 3])
        start_i = random.randint(0, n - seg_len)
        segment = r1.orders[start_i : start_i + seg_len]
        seg_w = sum(o.weight for o in segment)
        del r1.orders[start_i : start_i + seg_len]
        r1.total_weight -= seg_w
        r1.invalidate_cache()
        r2_idx = random.randint(0, len(solution)-1)
        r2 = solution[r2_idx]
        if r1 != r2 and r2.total_weight + seg_w > r2.family.max_capacity:
            r1.orders[start_i:start_i] = segment
            r1.total_weight += seg_w
            r1.invalidate_cache()
            return False, None
        ins_idx = random.randint(0, len(r2.orders))
        r2.orders[ins_idx:ins_idx] = segment
        r2.total_weight += seg_w
        r2.invalidate_cache()
        return True, ('or_opt', r1, r2, start_i, ins_idx, segment, seg_w)
    return False, None

def revert_move(info):
    op = info[0]
    if op == '2opt':
        r1, backup = info[1], info[2]
        r1.orders = backup
        r1.invalidate_cache()
    elif op == 'relocate':
        r1, r2, src_i, dst_i, order = info[1:]
        r2.orders.pop(dst_i)
        r2.total_weight -= order.weight
        r2.invalidate_cache()
        r1.orders.insert(src_i, order)
        r1.total_weight += order.weight
        r1.invalidate_cache()
    elif op == 'swap':
        r1, r2, i1, i2, o1, o2 = info[1:]
        r1.orders[i1] = o1; r1.total_weight += (o1.weight - o2.weight); r1.invalidate_cache()
        r2.orders[i2] = o2; r2.total_weight += (o2.weight - o1.weight); r2.invalidate_cache()
    elif op == 'or_opt':
        r1, r2, src_i, dst_i, segment, w = info[1:]
        del r2.orders[dst_i : dst_i + len(segment)]
        r2.total_weight -= w
        r2.invalidate_cache()
        r1.orders[src_i:src_i] = segment
        r1.total_weight += w
        r1.invalidate_cache()

def run_optimization(initial_solution, max_iter):
    curr_sol = initial_solution
    penalty_weight = 1.0 
    curr_score, curr_base, curr_delay = get_penalized_cost(curr_sol, penalty_weight)
    best_feasible_sol = None
    best_feasible_cost = float('inf')
    
    if curr_delay == 0.0:
        best_feasible_cost = curr_base
        best_feasible_sol = copy.deepcopy(curr_sol)

    T = curr_score * 0.05
    
    for i in range(1, max_iter + 1):
        if i % 1000 == 0:
            penalty_weight *= 1.2
            curr_score, _, _ = get_penalized_cost(curr_sol, penalty_weight)
            
        op = random.choice(['relocate', 'swap', '2opt', 'or_opt'])
        success, revert_info = apply_move(curr_sol, op)
        
        if not success: continue
        
        new_score, new_base, new_delay = get_penalized_cost(curr_sol, penalty_weight)
        delta = new_score - curr_score
        
        if delta < 0 or random.random() < math.exp(-delta / max(T, 0.001)):
            curr_score = new_score
            curr_delay = new_delay
            
            if new_delay == 0.0:
                if new_base < best_feasible_cost:
                    best_feasible_cost = new_base
                    # Deep copy needed because curr_sol changes
                    # Optimization: Don't copy full object tree, just struct
                    # But Python references are tricky. Full copy is safest.
                    best_feasible_sol = []
                    for r in curr_sol:
                        nr = Route(r.family, r.depot)
                        nr.orders = list(r.orders)
                        nr.total_weight = r.total_weight
                        best_feasible_sol.append(nr)
        else:
            revert_move(revert_info)
            
        T *= 0.9995
        
    return best_feasible_sol, best_feasible_cost

def main():
    print("===========================================")
    print("   CALIFRAIS SOLVER V29 (DOWNSIZER)   ")
    print("===========================================")
    
    report = []
    
    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        out_name = f"{OUTPUT_PREFIX}_{idx:02d}.csv"
        print(f"\n>>> PROCESSING {inst_name} ...")
        
        families, orders, depot = load_instance_data(inst_name)
        if not families: continue
            
        start_t = time.time()
        
        # 1. Start with Safe Solution
        current_sol = generate_safe_solution(families, orders, depot)
        best_g_sol = None
        best_g_cost = float('inf')
        
        # 2. Iterative Downsizing
        # Loop until we cannot reduce fleet further
        while True:
            n_trucks = len([r for r in current_sol if len(r.orders)>0])
            print(f"    Optimizing with {n_trucks} trucks...")
            
            # Run Opt
            optimized_sol, optimized_cost = run_optimization(current_sol, MAX_ITERATIONS)
            
            if optimized_sol is None:
                print("    -> Infeasible. Stopping downsizing.")
                break
            
            # We found a valid solution!
            print(f"    -> Valid! Cost: {optimized_cost:.2f}")
            
            if optimized_cost < best_g_cost:
                best_g_cost = optimized_cost
                best_g_sol = optimized_sol
                save_solution(best_g_sol, out_name)
            
            # Prepare for next round: Try to remove a truck
            # Identify truck with least weight/orders
            active_routes = [r for r in optimized_sol if len(r.orders) > 0]
            if not active_routes: break
            
            victim = min(active_routes, key=lambda r: r.total_weight)
            
            # Create new fleet without victim
            # Logic: We keep the objects but empty one. 
            # Ideally, we should remove the specific Family type of the victim? 
            # Or just empty it and let "relocate" move orders out?
            # V29 Strategy: Hard Delete.
            # We need to construct a new solution object
            
            next_attempt_sol = []
            orphans = list(victim.orders)
            
            for r in active_routes:
                if r != victim:
                    # Clone route
                    nr = Route(r.family, r.depot)
                    nr.orders = list(r.orders)
                    nr.total_weight = r.total_weight
                    next_attempt_sol.append(nr)
            
            # Distribute orphans via Regret/Random
            random.shuffle(orphans)
            for o in orphans:
                # Force into random remaining route
                if not next_attempt_sol: break # Should not happen
                target = random.choice(next_attempt_sol)
                target.add_order(o)
                
            current_sol = next_attempt_sol
            
        elapsed = time.time() - start_t
        report.append((inst_name, best_g_cost, elapsed))
        print(f"    [DONE] Best: {best_g_cost:.2f} | Time: {elapsed:.1f}s")

    print("\nFINAL REPORT:")
    for name, cost, t in report:
        print(f"{name:<15} | {cost:<10.2f} | {t:<6.1f}s")

if __name__ == "__main__":
    main()