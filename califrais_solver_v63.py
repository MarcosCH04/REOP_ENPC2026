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
#   CALIFRAIS SOLVER V57: GOD MODE
#   (Limited Access + Jackhammer + Diagnostics)
# ==========================================

# --- CONFIGURATION ---
MODE = 'SCOUT'  # Switch to 'MAIN' when you have a seed to polish

if MODE == 'MAIN':
    OUTPUT_PREFIX = "solution_v57_main"
    TARGET_CONFIG = {
        # MAIN MODE: Focused polishing on specific files
        # Ensure you update SEEDS with your best files
        'instance_10.csv': {'n': 21, 'fleet_indices': [2, 3, 4]}, 
        'instance_09.csv': {'n': 18, 'fleet_indices': [3]}, 
        'instance_08.csv': {'n': 15, 'fleet_indices': [3]}, 
        'instance_07.csv': {'n': 12, 'fleet_indices': [2]},
    }
    SEEDS = {
        'instance_10.csv': 'seed_10.csv',
        'instance_09.csv': 'seed_09.csv',
        'instance_08.csv': 'seed_08.csv',
        'instance_07.csv': 'seed_07.csv',
    }

elif MODE == 'SCOUT':
    OUTPUT_PREFIX = "solution_v57_scout"
    TARGET_CONFIG = {
        # INSTANCE 10: N=20 (THE KILL SHOT)
        # Strategy: Allow all families (1, 2, 3), BUT limit Family 2 to max 2.
        # This prevents "Anchor" fleets while allowing strategic "Salt".
        'instance_10.csv': {
            'n': 20, 
            'allowed_families': [1, 2, 3], 
            'max_counts': {2: 2},  # <--- MAX 2 ANCHORS
            'top_n': 50
        }, 

        # INSTANCE 09: N=17 (THE BOTTLENECK)
        # Strategy: Same. Banning pure Family 2 fleets.
        'instance_09.csv': {
            'n': 17, 
            'allowed_families': [1, 2, 3],
            'max_counts': {2: 2}, 
            'top_n': 50
        }, 

        # INSTANCE 08: N=14 (THE HAIL MARY)
        'instance_08.csv': {
            'n': 14, 
            'allowed_families': [1, 2, 3],
            'max_counts': {2: 2},
            'top_n': 30
        },
    }
    SEEDS = {} 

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

# --- TRICK 1: THE JACKHAMMER (Adaptive Destruction) ---
def destroy_solution(solution, n_remove=15):
    # 20% chance to drop a "Bomb" (remove 35% of orders)
    # 80% chance to use a "Scalpel" (remove 5-20 orders)
    total_orders = sum(len(r.orders) for r in solution)
    if random.random() < 0.2:
        target_remove = int(total_orders * 0.35) 
    else:
        target_remove = random.randint(5, 20)
        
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

# --- TRICK 2: DIAGNOSTIC ENGINE + TRICK 3: DEEP FREEZE ---
def run_optimization(initial_solution, max_iter, all_orders_count):
    curr_sol = initial_solution; penalty_weight = 0.5 
    curr_score, curr_base, curr_delay = get_penalized_cost(curr_sol, penalty_weight)
    
    best_feasible_sol = None; best_feasible_cost = float('inf')
    min_cap_overflow = float('inf'); min_time_delay = float('inf')
    
    cnt = sum(len(r.orders) for r in curr_sol)
    if curr_delay == 0.0 and cnt == all_orders_count: 
        best_feasible_cost = curr_base; best_feasible_sol = copy.deepcopy(curr_sol)

    T = curr_score * 0.05
    for i in range(max_iter):
        op = random.choice(['swap', '2opt', 'relocate'])
        success, revert_info = apply_move(curr_sol, op)
        if not success: continue
        
        new_score, new_base, new_delay = get_penalized_cost(curr_sol, penalty_weight)
        
        # Diagnostic Tracking
        current_cap_overflow = 0
        for r in curr_sol:
             if r.total_weight > r.family.max_capacity:
                 current_cap_overflow += (r.total_weight - r.family.max_capacity)
        if current_cap_overflow < min_cap_overflow: min_cap_overflow = current_cap_overflow
        if new_delay < min_time_delay: min_time_delay = new_delay
        
        delta = new_score - curr_score
        
        if delta < 0 or random.random() < math.exp(-delta / max(T, 0.001)):
            curr_score = new_score; curr_delay = new_delay
            if new_delay == 0.0 and current_cap_overflow == 0:
                final_cnt = sum(len(r.orders) for r in curr_sol)
                if final_cnt == all_orders_count and new_base < best_feasible_cost:
                    best_feasible_cost = new_base; best_feasible_sol = copy.deepcopy(curr_sol)
        else:
            revert_move(revert_info)
        
        if i % 1000 == 0:
            penalty_weight = penalty_weight * 1.2 if curr_delay > 0 else max(0.5, penalty_weight * 0.9)
            curr_score, _, _ = get_penalized_cost(curr_sol, penalty_weight)
        
        # TRICK 3: SLOW COOLING
        T *= 0.99995 

    # FINAL DIAGNOSTIC REPORT
    if best_feasible_sol is None and MODE == 'SCOUT':
        # Only print if it was remarkably close (e.g. < 500kg overflow or < 60 mins delay)
        if min_cap_overflow < 1000 or min_time_delay < 3600:
            fleet_ids = sorted([r.family.id for r in curr_sol])
            print(f"[DIAGNOSTIC] Fleet {fleet_ids} FAILED. Best Gap: Cap={int(min_cap_overflow)}kg, Time={int(min_time_delay)}s")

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

# --- V57 FLEET GENERATION (Supports Constraints) ---
def get_fleets(families, orders, n, constraints=None, top_n=20):
    # constraints format: {family_id: max_allowed_count}
    iterable = itertools.combinations_with_replacement(families, n)
    valid = []
    w = sum(o.weight for o in orders)
    
    for mix in iterable:
        m = list(mix)
        
        # Constraint Check (The "Salt" Logic)
        if constraints:
            violation = False
            for fam_id, limit in constraints.items():
                count = sum(1 for f in m if f.id == fam_id)
                if count > limit:
                    violation = True
                    break
            if violation: continue

        if sum(f.max_capacity for f in m) >= w:
            valid.append((sum(f.rental_cost for f in m), m))
            
    valid.sort(key=lambda x: x[0])
    
    seen = set(); final = []
    for c, m in valid:
        h = tuple(sorted([f.id for f in m]))
        if h not in seen: final.append(m); seen.add(h)
        if len(final) >= top_n: break
    return final

# --- CLEAN WRAPPER ---
def solve_wrapper(args):
    try:
        fleet_list, inst_key, iters, run_id, seed_file = args
        families, orders, depot = load_data(inst_key)
        if not families: return None, float('inf'), inst_key, []
        
        fam_map = {f.id: f for f in families}
        fleet_objs = [fam_map[fid] for fid in fleet_list]

        random.seed(time.time() + run_id * 10000 + os.getpid())
        
        init = None
        if seed_file and os.path.exists(seed_file) and MODE == 'MAIN':
             try:
                loaded = load_solution_csv(seed_file, families, orders, depot)
                if loaded:
                     loaded_ids = sorted([r.family.id for r in loaded])
                     current_ids = sorted([f.id for f in fleet_objs])
                     if loaded_ids == current_ids:
                         init = loaded
             except: pass
             
        if init is None:
            init = repair_solution([Route(f, depot) for f in fleet_objs], list(orders))
            
        sol, cost = run_optimization(init, iters, len(orders))
        return sol, cost, inst_key, sorted([f.id for f in fleet_objs])
    except Exception as e:
        return None, float('inf'), None, []

# --- V57 MAIN (Handles Constraints) ---
def main():
    print(f"==================================================")
    print(f"   CALIFRAIS SOLVER V57: {MODE} MODE (LIMITED ACCESS)")
    print(f"==================================================")
    
    num_workers = multiprocessing.cpu_count() - 1 
    ALL_TASKS = []
    GLOBAL_BEST = {} 

    for key, conf in TARGET_CONFIG.items():
        if not os.path.exists(key): 
            print(f"[WARNING] Skipping {key}, file not found.")
            continue
        print(f"Loading {key} config...")
        families, orders, depot = load_data(key)
        
        # 1. Allowed Families (Pre-Filter)
        allowed = conf.get('allowed_families')
        if allowed:
            families = [f for f in families if f.id in allowed]
            
        # 2. Get Constraints (Max Counts)
        max_counts = conf.get('max_counts', {}) 
        
        limit = conf.get('top_n', 20)
        
        # 3. Generate Fleets
        fleets = get_fleets(families, orders, conf['n'], constraints=max_counts, top_n=limit)
        
        print(f"  -> Generated {len(fleets)} fleets (Constraints: {max_counts})")
        
        # 4. Filter for Main Mode (if fleet_indices are set)
        final_fleets = fleets
        target_indices = conf.get('fleet_indices')
        if target_indices:
            final_fleets = []
            for idx in target_indices:
                if idx < len(fleets):
                    final_fleets.append(fleets[idx])

        seed_file = SEEDS.get(key)
        GLOBAL_BEST[key] = 999999.0 

        for i, fleet in enumerate(final_fleets):
            fleet_ids = [f.id for f in fleet]
            runs = 50 
            iters = 500000 
            for r in range(runs): 
                ALL_TASKS.append((fleet_ids, key, iters, r, seed_file))
    
    print(f"\n>>> QUEUED {len(ALL_TASKS)} TASKS. SHUFFLING... <<<")
    random.shuffle(ALL_TASKS)
    
    print(f"Starting execution. Please wait for first results (approx 3-5 mins)...")
    with multiprocessing.Pool(processes=num_workers) as pool:
        for sol, cost, key, f_ids in pool.imap_unordered(solve_wrapper, ALL_TASKS):
            if sol is not None:
                is_improvement = cost < GLOBAL_BEST.get(key, 999999)
                
                if MODE == 'SCOUT':
                    if cost < 30000: # Lax threshold to catch anything feasible
                        print(f"\n!!! GOLD FOUND [{key}] Cost: {cost:.2f} !!!")
                        winsound.Beep(2500, 1000) 
                        winsound.Beep(2500, 1000)
                        f_name = f"{OUTPUT_PREFIX}_{key[-6:-4]}_N{len(f_ids)}_{int(cost)}.csv"
                        save_solution(sol, f_name)
                        
                elif MODE == 'MAIN':
                    if is_improvement:
                        print(f"\n*** NEW BEST [{key}] {cost:.2f} (Was {GLOBAL_BEST.get(key)}) ***")
                        winsound.Beep(1000, 300) 
                        f_name = f"{OUTPUT_PREFIX}_{key[-6:-4]}_N{len(f_ids)}_{int(cost)}.csv"
                        save_solution(sol, f_name)
                        seed_path = SEEDS.get(key)
                        if seed_path:
                            try:
                                save_solution(sol, seed_path)
                            except: pass
                        GLOBAL_BEST[key] = cost
                    else:
                        if cost < 35000: print(f"[{key}] {cost:.2f}")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()