import pandas as pd
import numpy as np
import math
import random
import time
import sys
import os
import itertools
import multiprocessing
import copy
import winsound 
from numba import jit

# ==========================================
#   CALIFRAIS SOLVER V63: THE SNIPER (v2)
#   (Hyper-Polishing Small Instances 03-06)
#   * Now pre-calculates costs to avoid false positives *
# ==========================================

MODE = 'MAIN'
OUTPUT_PREFIX = "solution_v63_sniper"

# TARGETS: The small files you uploaded
TARGET_FILES = [
    'solution_03.csv',
    'solution_04.csv',
    'solution_05.csv',
    'solution_06.csv'
]

# Map filenames to instance keys
FILE_MAP = {
    'solution_03.csv': 'instance_03.csv',
    'solution_04.csv': 'instance_04.csv',
    'solution_05.csv': 'instance_05.csv',
    'solution_06.csv': 'instance_06.csv',
}

# --- PHYSICS ENGINE (NUMBA) ---
RHO = 6.371e6

@jit(nopython=True)
def fast_primitive_math(t, a0, a1, a2, a3, b1, b2, b3):
    omega = 2 * math.pi / 86400
    val = a0 * t
    kw1 = omega
    val += (a1 * math.sin(kw1 * t) - b1 * math.cos(kw1 * t)) / kw1
    kw2 = 2 * omega
    val += (a2 * math.sin(kw2 * t) - b2 * math.cos(kw2 * t)) / kw2
    kw3 = 3 * omega
    val += (a3 * math.sin(kw3 * t) - b3 * math.cos(kw3 * t)) / kw3
    return val

class VehicleFamily:
    def __init__(self, row):
        self.id = int(row['family'])
        self.max_capacity = float(row['max_capacity'])
        self.rental_cost = float(row['rental_cost'])
        self.fuel_cost = float(row['fuel_cost'])
        self.radius_cost = float(row['radius_cost'])
        self.speed = float(row['speed'])
        self.parking_time = float(row['parking_time'])
        self.a0 = float(row['fourier_cos_0']); self.a1 = float(row['fourier_cos_1'])
        self.a2 = float(row['fourier_cos_2']); self.a3 = float(row['fourier_cos_3'])
        self.b1 = float(row['fourier_sin_1']); self.b2 = float(row['fourier_sin_2']); self.b3 = float(row['fourier_sin_3'])

    def get_travel_time(self, start_t, distance):
        ref_driving_time = distance / self.speed
        t_end_ref = start_t + ref_driving_time
        val_end = fast_primitive_math(t_end_ref, self.a0, self.a1, self.a2, self.a3, self.b1, self.b2, self.b3)
        val_start = fast_primitive_math(start_t, self.a0, self.a1, self.a2, self.a3, self.b1, self.b2, self.b3)
        return (val_end - val_start) + self.parking_time

class Order:
    def __init__(self, row, depot_lat):
        self.id = int(row['id'])
        self.lat = float(row['latitude'])
        self.lon = float(row['longitude'])
        self.weight = float(row['order_weight']) if pd.notna(row['order_weight']) else 0.0
        self.window_start = float(row['window_start']) if pd.notna(row['window_start']) else 0.0
        self.window_end = float(row['window_end']) if pd.notna(row['window_end']) else 172800.0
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

    def calculate_metrics(self):
        if self._cached_metrics is not None: return self._cached_metrics
        if self.total_weight > self.family.max_capacity: return (float('inf'), float('inf'))
        possible_starts = range(0, 3601, 60)
        best_delay = float('inf')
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
            total_delay = 0.0
            for i, order in enumerate(self.orders):
                travel = self.family.get_travel_time(curr_t, dists[i])
                arrival = curr_t + travel
                if arrival > order.window_end:
                    total_delay += (arrival - order.window_end)
                    start_service = arrival
                else:
                    start_service = max(arrival, order.window_start)
                curr_t = start_service + order.duration
            if total_delay < best_delay:
                best_delay = total_delay
                if best_delay == 0.0: break 
        
        c_rental = self.family.rental_cost
        c_fuel = self.family.fuel_cost * total_dist_manhattan
        c_radius = 0.0
        if len(self.orders) > 1:
            coords = [(o.x, o.y) for o in self.orders]
            max_diam = 0.0
            for i in range(len(coords)):
                for j in range(i + 1, len(coords)):
                    dx = coords[i][0] - coords[j][0]; dy = coords[i][1] - coords[j][1]
                    d = math.sqrt(dx*dx + dy*dy)
                    if d > max_diam: max_diam = d
            c_radius = self.family.radius_cost * (0.5 * max_diam)
        base_cost = c_rental + c_fuel + c_radius
        self._cached_metrics = (base_cost, best_delay)
        return (base_cost, best_delay)

    def invalidate_cache(self): self._cached_metrics = None

def load_solution_csv(filename, families, orders, depot):
    if not os.path.exists(filename): return None
    try:
        df = pd.read_csv(filename)
        order_map = {o.id: o for o in orders}; fam_map = {f.id: f for f in families}
        new_routes = []
        for _, row in df.iterrows():
            fam_id = int(row['family'])
            if fam_id not in fam_map: return None 
            route = Route(fam_map[fam_id], depot)
            for col in df.columns:
                if col.startswith('order_') and pd.notna(row[col]) and row[col] != '':
                    oid = int(row[col])
                    if oid in order_map:
                        obj = order_map[oid]; route.orders.append(obj); route.total_weight += obj.weight
            new_routes.append(route)
        return new_routes
    except Exception: return None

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

# --- SNIPER DESTRUCTION ---
def destroy_solution(solution, n_remove=15):
    # 50% Bomb / 50% Scalpel
    total_orders = sum(len(r.orders) for r in solution)
    if random.random() < 0.5:
        target_remove = int(total_orders * 0.50) 
    else:
        target_remove = random.randint(3, 10)
        
    new_sol = [Route(r.family, r.depot) for r in solution]
    for i, r in enumerate(solution): 
        new_sol[i].orders = list(r.orders)
        new_sol[i].total_weight = r.total_weight
    
    all_assigned = []
    for r_idx, r in enumerate(new_sol):
        for o_idx, order in enumerate(r.orders): 
            all_assigned.append((r_idx, o_idx))
            
    if len(all_assigned) < target_remove: target_remove = len(all_assigned)
    to_remove = random.sample(all_assigned, target_remove)
    to_remove.sort(key=lambda x: (x[0], x[1]), reverse=True)
    
    removed_orders = []
    for r_idx, o_idx in to_remove:
        order = new_sol[r_idx].orders.pop(o_idx)
        new_sol[r_idx].total_weight -= order.weight
        removed_orders.append(order)
        new_sol[r_idx].invalidate_cache()
        
    return new_sol, removed_orders

def repair_solution(solution, unassigned):
    routes = solution
    while unassigned:
        best_order_idx = -1; max_regret = -1; best_insertion = None 
        for i, order in enumerate(unassigned):
            costs = []
            for r_idx, route in enumerate(routes):
                if route.total_weight + order.weight > route.family.max_capacity: continue
                best_r_cost = float('inf'); best_r_pos = -1
                for pos in range(len(route.orders) + 1):
                    prev = route.orders[pos-1] if pos > 0 else route.depot
                    curr = route.orders[pos] if pos < len(route.orders) else route.depot
                    dist_inc = (abs(prev.x - order.x) + abs(prev.y - order.y) + abs(order.x - curr.x) + abs(order.y - curr.y) - (abs(prev.x - curr.x) + abs(prev.y - curr.y)))
                    if dist_inc < best_r_cost: best_r_cost = dist_inc; best_r_pos = pos
                if best_r_pos != -1: costs.append((best_r_cost, r_idx, best_r_pos))
            costs.sort(key=lambda x: x[0])
            if not costs: break 
            regret = costs[1][0] - costs[0][0] if len(costs) > 1 else 99999
            if regret > max_regret: max_regret = regret; best_order_idx = i; best_insertion = costs[0]
        if best_order_idx != -1:
            order = unassigned.pop(best_order_idx); _, r_idx, pos = best_insertion
            routes[r_idx].orders.insert(pos, order); routes[r_idx].total_weight += order.weight; routes[r_idx].invalidate_cache()
        else: break
    return routes

def apply_move(solution, operator_type):
    valid_idxs = [i for i, r in enumerate(solution) if len(r.orders) > 0]
    if not valid_idxs: return False, None
    r1_idx = random.choice(valid_idxs); r1 = solution[r1_idx]
    if operator_type == '2opt':
        if len(r1.orders) < 3: return False, None
        i = random.randint(0, len(r1.orders)-2); j = random.randint(i+1, len(r1.orders))
        backup = list(r1.orders); r1.orders[i:j] = reversed(r1.orders[i:j]); r1.invalidate_cache()
        return True, ('2opt', r1, backup)
    elif operator_type == 'swap':
        r2_idx = random.choice(valid_idxs); r2 = solution[r2_idx]
        if not r1.orders or not r2.orders: return False, None
        i1 = random.randrange(len(r1.orders)); i2 = random.randrange(len(r2.orders)); o1, o2 = r1.orders[i1], r2.orders[i2]
        if r1 != r2:
            if r1.total_weight - o1.weight + o2.weight > r1.family.max_capacity: return False, None
            if r2.total_weight - o2.weight + o1.weight > r2.family.max_capacity: return False, None
        r1.orders[i1] = o2; r1.total_weight += (o2.weight - o1.weight); r1.invalidate_cache()
        r2.orders[i2] = o1; r2.total_weight += (o1.weight - o2.weight); r2.invalidate_cache()
        return True, ('swap', r1, r2, i1, i2, o1, o2)
    elif operator_type == 'relocate':
        if not r1.orders: return False, None
        r2_idx = random.randint(0, len(solution)-1); r2 = solution[r2_idx]
        o_idx = random.randrange(len(r1.orders)); order = r1.orders[o_idx]
        if r1 != r2 and r2.total_weight + order.weight > r2.family.max_capacity: return False, None
        r1.orders.pop(o_idx); r1.total_weight -= order.weight; r1.invalidate_cache()
        ins_idx = random.randint(0, len(r2.orders)); r2.orders.insert(ins_idx, order); r2.total_weight += order.weight; r2.invalidate_cache()
        return True, ('relocate', r1, r2, o_idx, ins_idx, order)
    return False, None

def revert_move(info):
    op = info[0]
    if op == '2opt':
        r1, backup = info[1], info[2]
        r1.orders = backup
        r1.invalidate_cache()
    elif op == 'swap':
        r1, r2, i1, i2, o1, o2 = info[1:]
        r1.orders[i1] = o1; r1.total_weight += (o1.weight - o2.weight); r1.invalidate_cache()
        r2.orders[i2] = o2; r2.total_weight += (o2.weight - o1.weight); r2.invalidate_cache()
    elif op == 'relocate':
        r1, r2, src_i, dst_i, order = info[1:]
        r2.orders.pop(dst_i)
        r2.total_weight -= order.weight
        r2.invalidate_cache()
        r1.orders.insert(src_i, order)
        r1.total_weight += order.weight
        r1.invalidate_cache()

def get_penalized_cost(solution, penalty_weight):
    total_base = 0.0; total_delay = 0.0; total_cap_overflow = 0.0
    for r in solution:
        if len(r.orders) == 0: continue
        if r.total_weight > r.family.max_capacity: total_cap_overflow += (r.total_weight - r.family.max_capacity)
        base, delay = r.calculate_metrics()
        total_base += base; total_delay += delay
    return total_base + (total_delay * penalty_weight) + (total_cap_overflow * 100000.0), total_base, total_delay

# --- SUPER DEEP FREEZE ---
def run_optimization(initial_solution, max_iter, all_orders_count):
    curr_sol = initial_solution; penalty_weight = 0.5 
    curr_score, curr_base, curr_delay = get_penalized_cost(curr_sol, penalty_weight)
    
    best_feasible_sol = None; best_feasible_cost = float('inf')
    
    cnt = sum(len(r.orders) for r in curr_sol)
    if curr_delay == 0.0 and cnt == all_orders_count: 
        best_feasible_cost = curr_base; best_feasible_sol = copy.deepcopy(curr_sol)

    T = curr_score * 0.1 
    for i in range(max_iter):
        op = random.choice(['swap', '2opt', 'relocate'])
        success, revert_info = apply_move(curr_sol, op)
        if not success: continue
        
        new_score, new_base, new_delay = get_penalized_cost(curr_sol, penalty_weight)
        delta = new_score - curr_score
        
        if delta < 0 or random.random() < math.exp(-delta / max(T, 0.001)):
            curr_score = new_score; curr_delay = new_delay
            if new_delay == 0.0:
                final_cnt = sum(len(r.orders) for r in curr_sol)
                if final_cnt == all_orders_count and new_base < best_feasible_cost:
                    best_feasible_cost = new_base; best_feasible_sol = copy.deepcopy(curr_sol)
        else:
            revert_move(revert_info)
        
        if i % 1000 == 0:
            penalty_weight = penalty_weight * 1.2 if curr_delay > 0 else max(0.5, penalty_weight * 0.9)
            curr_score, _, _ = get_penalized_cost(curr_sol, penalty_weight)
        
        T *= 0.999999 

    return best_feasible_sol, best_feasible_cost

def load_data(inst_name):
    if not os.path.exists(inst_name): return None, None, None
    if not os.path.exists('vehicles.csv'): return None, None, None
    v_df = pd.read_csv('vehicles.csv')
    families = [VehicleFamily(row) for _, row in v_df.iterrows()]
    i_df = pd.read_csv(inst_name); depot_row = i_df.iloc[0]; depot_lat = depot_row['latitude']
    depot = Order(depot_row, depot_lat)
    orders = [Order(row, depot_lat) for _, row in i_df.iloc[1:].iterrows()]
    return families, orders, depot

def get_initial_cost(filename):
    # Calculates the cost of the file as-is
    inst_key = FILE_MAP.get(filename)
    if not inst_key: return 999999.0
    families, orders, depot = load_data(inst_key)
    if not families: return 999999.0
    
    sol = load_solution_csv(filename, families, orders, depot)
    if not sol: return 999999.0
    
    total_base = 0.0
    for r in sol:
        if len(r.orders) == 0: continue
        base, delay = r.calculate_metrics()
        total_base += base
        if delay > 0: return 999999.0 # If seed is invalid, restart
    return total_base

def solve_wrapper(args):
    try:
        seed_file, iters, run_id = args
        inst_key = FILE_MAP.get(seed_file)
        if not inst_key: return None, float('inf'), seed_file, []
        
        families, orders, depot = load_data(inst_key)
        if not families: return None, float('inf'), inst_key, []
        
        random.seed(time.time() + run_id * 10000 + os.getpid())
        
        init = load_solution_csv(seed_file, families, orders, depot)
        if not init: return None, float('inf'), inst_key, []
            
        sol, cost = run_optimization(init, iters, len(orders))
        f_ids = sorted([r.family.id for r in sol]) if sol else []
        return sol, cost, seed_file, f_ids
    except Exception as e:
        return None, float('inf'), None, []

def main():
    print(f"==================================================")
    print(f"   CALIFRAIS SOLVER V63: THE SNIPER (CORRECTED)")
    print(f"==================================================")
    
    num_workers = multiprocessing.cpu_count() - 1 
    ALL_TASKS = []
    GLOBAL_BEST = {} 

    # --- PRE-CALCULATE BASELINE COSTS ---
    print("Auditing input files...")
    for filename in TARGET_FILES:
        if not os.path.exists(filename): 
            print(f"[WARNING] {filename} not found.")
            continue
        
        base_cost = get_initial_cost(filename)
        GLOBAL_BEST[filename] = base_cost
        print(f"  -> {filename}: Starting Cost = {base_cost:.2f}")
        
        runs = 50
        iters = 5000000 
        for r in range(runs): 
            ALL_TASKS.append((filename, iters, r))

    print(f"\n>>> QUEUED {len(ALL_TASKS)} SNIPER TASKS. <<<")
    random.shuffle(ALL_TASKS)
    
    with multiprocessing.Pool(processes=num_workers) as pool:
        for sol, cost, key, f_ids in pool.imap_unordered(solve_wrapper, ALL_TASKS):
            if sol is not None:
                is_improvement = cost < GLOBAL_BEST.get(key, 999999)
                
                if is_improvement:
                    print(f"\n*** SNIPER HIT [{key}] {cost:.2f} (Was {GLOBAL_BEST.get(key)}) ***")
                    winsound.Beep(1000, 300) 
                    
                    try:
                        save_solution(sol, key)
                        print(f"    -> File '{key}' UPDATED.")
                    except: pass
                    
                    GLOBAL_BEST[key] = cost
                else:
                    if random.random() < 0.05:
                        print(f"[{key}] {cost:.2f} (No improve)")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()