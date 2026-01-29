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
from numba import jit

# ==========================================
#   CALIFRAIS SOLVER V41: TURBO CASCADE
#   (Numba Accelerated + Hybrid Search)
# ==========================================

OUTPUT_PREFIX = "solution_v41"
VEHICLES_FILE = 'vehicles.csv'

# --- SEED MAPPING ---
# Ensure these files exist in your folder!
SEEDS = {
    'instance_07.csv': 'seed_07.csv', # Your N=12
    'instance_08.csv': 'seed_08.csv', # Your N=15
    'instance_09.csv': 'seed_09.csv', # Your N=19
    'instance_10.csv': 'seed_10.csv', # Your N=24 (Fleet 3 Winner)
}

# --- BATTLE PLAN ---
TARGET_CONFIG = {
    # PHASE 1: THE ATTACK (Search for lower N)
    # ----------------------------------------
    # Instance 10: Attempt N=23. Testing Heavy Fleets.
    'instance_10.csv': {'n': 23, 'fleet_indices': [2, 3, 4], 'mode': 'SEARCH'},

    # Instance 09: Attempt N=18. Testing Heavy Fleets.
    'instance_09.csv': {'n': 18, 'fleet_indices': [3, 4, 5], 'mode': 'SEARCH'},

    # PHASE 2: THE DEFENSE (Polish existing N)
    # ----------------------------------------
    # Instance 10: Polish N=24 (Fleet 3 / Index 2).
    'instance_10_polish': {'filename': 'instance_10.csv', 'n': 24, 'fleet_indices': [2], 'mode': 'POLISH'},

    # Instance 09: Polish N=19 (Fleets 2 & 3).
    'instance_09_polish': {'filename': 'instance_09.csv', 'n': 19, 'fleet_indices': [2, 3], 'mode': 'POLISH'},

    # Instance 08: Polish N=15 (Fleet 3 / Index 2 or 3).
    'instance_08_polish': {'filename': 'instance_08.csv', 'n': 15, 'fleet_indices': [3], 'mode': 'POLISH'},

    # Instance 07: Polish N=12 (Fleet 3 / Index 2).
    'instance_07_polish': {'filename': 'instance_07.csv', 'n': 12, 'fleet_indices': [2], 'mode': 'POLISH'},
}

# --- PHYSICS ENGINE (NUMBA ACCELERATED) ---
RHO = 6.371e6

@jit(nopython=True)
def fast_primitive_math(t, a0, a1, a2, a3, b1, b2, b3):
    """JIT-Compiled Physics Kernel. No Python overhead."""
    omega = 2 * math.pi / 86400
    
    # k=0
    val = a0 * t
    
    # k=1
    kw1 = omega
    val += (a1 * math.sin(kw1 * t) - b1 * math.cos(kw1 * t)) / kw1
    
    # k=2
    kw2 = 2 * omega
    val += (a2 * math.sin(kw2 * t) - b2 * math.cos(kw2 * t)) / kw2
    
    # k=3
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
        
        # Unpack for Numba
        self.a0 = float(row['fourier_cos_0'])
        self.a1 = float(row['fourier_cos_1'])
        self.a2 = float(row['fourier_cos_2'])
        self.a3 = float(row['fourier_cos_3'])
        
        self.b1 = float(row['fourier_sin_1'])
        self.b2 = float(row['fourier_sin_2'])
        self.b3 = float(row['fourier_sin_3'])

    def get_travel_time(self, start_t, distance):
        ref_driving_time = distance / self.speed
        t_end_ref = start_t + ref_driving_time
        
        # Call Numba Kernel
        val_end = fast_primitive_math(t_end_ref, self.a0, self.a1, self.a2, self.a3, 
                                                 self.b1, self.b2, self.b3)
        val_start = fast_primitive_math(start_t, self.a0, self.a1, self.a2, self.a3, 
                                                 self.b1, self.b2, self.b3)
                                                 
        weighted_time = val_end - val_start
        return weighted_time + self.parking_time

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

    def calculate_metrics(self):
        if self._cached_metrics is not None: return self._cached_metrics
        if self.total_weight > self.family.max_capacity:
            return (float('inf'), float('inf'))

        # Check every minute
        possible_starts = range(0, 3601, 60)
        best_delay = float('inf')
        
        # Pre-calc Manhattan dists
        dists = []
        curr = self.depot
        for o in self.orders:
            d = abs(curr.x - o.x) + abs(curr.y - o.y)
            dists.append(d)
            curr = o
        dists.append(abs(curr.x - self.depot.x) + abs(curr.y - self.depot.y))
        total_dist_manhattan = sum(dists)
        
        # Time Window Logic
        for start_t in possible_starts:
            curr_t = start_t
            total_delay = 0.0
            for i, order in enumerate(self.orders):
                dist = dists[i]
                travel = self.family.get_travel_time(curr_t, dist)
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
                    dx = coords[i][0] - coords[j][0]
                    dy = coords[i][1] - coords[j][1]
                    d = math.sqrt(dx*dx + dy*dy)
                    if d > max_diam: max_diam = d
            c_radius = self.family.radius_cost * (0.5 * max_diam)
            
        base_cost = c_rental + c_fuel + c_radius
        self._cached_metrics = (base_cost, best_delay)
        return (base_cost, best_delay)

    def invalidate_cache(self):
        self._cached_metrics = None

# --- HELPERS ---

def load_solution_csv(filename, families, orders, depot):
    if not os.path.exists(filename): return None
    try:
        df = pd.read_csv(filename)
        order_map = {o.id: o for o in orders}
        fam_map = {f.id: f for f in families}
        new_routes = []
        for _, row in df.iterrows():
            fam_id = int(row['family'])
            if fam_id not in fam_map: return None 
            route = Route(fam_map[fam_id], depot)
            for col in df.columns:
                if col.startswith('order_') and pd.notna(row[col]) and row[col] != '':
                    oid = int(row[col])
                    if oid in order_map:
                        obj = order_map[oid]
                        route.orders.append(obj)
                        route.total_weight += obj.weight
            new_routes.append(route)
        return new_routes
    except Exception:
        return None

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

# --- OPERATORS ---

def destroy_solution(solution, n_remove=15):
    new_sol = [Route(r.family, r.depot) for r in solution]
    for i, r in enumerate(solution):
        new_sol[i].orders = list(r.orders) 
        new_sol[i].total_weight = r.total_weight
    all_assigned = []
    for r_idx, r in enumerate(new_sol):
        for o_idx, order in enumerate(r.orders):
            all_assigned.append((r_idx, o_idx))
    if len(all_assigned) < n_remove: n_remove = len(all_assigned)
    to_remove = random.sample(all_assigned, n_remove)
    to_remove.sort(key=lambda x: (x[0], x[1]), reverse=True)
    removed_orders = []
    for r_idx, o_idx in to_remove:
        order = new_sol[r_idx].orders.pop(o_idx)
        new_sol[r_idx].total_weight -= order.weight
        removed_orders.append(order)
        new_sol[r_idx].invalidate_cache()
    return new_sol, removed_orders

def destroy_spatial(solution, n_remove=15):
    new_sol = [Route(r.family, r.depot) for r in solution]
    for i, r in enumerate(solution):
        new_sol[i].orders = list(r.orders) 
        new_sol[i].total_weight = r.total_weight
    all_assigned = []
    for r_idx, r in enumerate(new_sol):
        for o_idx, order in enumerate(r.orders):
            all_assigned.append({'r': r_idx, 'o': o_idx, 'x': order.x, 'y': order.y})
    if len(all_assigned) < n_remove: return new_sol, []
    seed = random.choice(all_assigned)
    for item in all_assigned:
        dx = item['x'] - seed['x']
        dy = item['y'] - seed['y']
        item['dist'] = dx*dx + dy*dy
    all_assigned.sort(key=lambda x: x['dist'])
    to_remove = all_assigned[:n_remove]
    to_remove_indices = [(item['r'], item['o']) for item in to_remove]
    to_remove_indices.sort(key=lambda x: (x[0], x[1]), reverse=True)
    removed_orders = []
    for r_idx, o_idx in to_remove_indices:
        order = new_sol[r_idx].orders.pop(o_idx)
        new_sol[r_idx].total_weight -= order.weight
        removed_orders.append(order)
        new_sol[r_idx].invalidate_cache()
    return new_sol, removed_orders

def repair_solution(solution, unassigned):
    routes = solution
    while unassigned:
        best_order_idx = -1
        max_regret = -1
        best_insertion = None 
        for i, order in enumerate(unassigned):
            costs = []
            for r_idx, route in enumerate(routes):
                if route.total_weight + order.weight > route.family.max_capacity: continue
                best_r_cost = float('inf')
                best_r_pos = -1
                for pos in range(len(route.orders) + 1):
                    prev = route.orders[pos-1] if pos > 0 else route.depot
                    curr = route.orders[pos] if pos < len(route.orders) else route.depot
                    dist_inc = (abs(prev.x - order.x) + abs(prev.y - order.y) +
                                abs(order.x - curr.x) + abs(order.y - curr.y) -
                                (abs(prev.x - curr.x) + abs(prev.y - curr.y)))
                    if dist_inc < best_r_cost:
                        best_r_cost = dist_inc
                        best_r_pos = pos
                if best_r_pos != -1: costs.append((best_r_cost, r_idx, best_r_pos))
            costs.sort(key=lambda x: x[0])
            if not costs: break 
            if len(costs) == 1: regret = 99999
            else: regret = costs[1][0] - costs[0][0]
            if regret > max_regret:
                max_regret = regret
                best_order_idx = i
                best_insertion = costs[0]
        if best_order_idx != -1:
            order = unassigned.pop(best_order_idx)
            _, r_idx, pos = best_insertion
            routes[r_idx].orders.insert(pos, order)
            routes[r_idx].total_weight += order.weight
            routes[r_idx].invalidate_cache()
        else: break
    return routes

def apply_move(solution, operator_type):
    valid_idxs = [i for i, r in enumerate(solution) if len(r.orders) > 0]
    if not valid_idxs: return False, None
    r1_idx = random.choice(valid_idxs)
    r1 = solution[r1_idx]
    if operator_type == '2opt':
        if len(r1.orders) < 3: return False, None
        i = random.randint(0, len(r1.orders)-2)
        j = random.randint(i+1, len(r1.orders))
        backup = list(r1.orders)
        r1.orders[i:j] = reversed(r1.orders[i:j])
        r1.invalidate_cache()
        return True, ('2opt', r1, backup)
    elif operator_type == 'swap':
        r2_idx = random.choice(valid_idxs)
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
    elif operator_type == 'relocate':
        if not r1.orders: return False, None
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
    cost = total_base + (total_delay * penalty_weight) + (total_cap_overflow * 100000.0)
    return cost, total_base, total_delay

def run_optimization(initial_solution, max_iter, all_orders_count):
    curr_sol = initial_solution
    penalty_weight = 0.5 
    curr_score, curr_base, curr_delay = get_penalized_cost(curr_sol, penalty_weight)
    
    best_feasible_sol = None
    best_feasible_cost = float('inf')
    
    cnt = sum(len(r.orders) for r in curr_sol)
    if curr_delay == 0.0 and cnt == all_orders_count:
        best_feasible_cost = curr_base
        best_feasible_sol = copy.deepcopy(curr_sol)

    T = curr_score * 0.05
    
    for i in range(max_iter):
        is_lns = (i % 500 == 0) or (random.random() < 0.02)
        candidate_sol = None
        revert_info = None
        
        if is_lns:
            if random.random() < 0.5:
                temp_sol, removed = destroy_solution(curr_sol, n_remove=random.randint(15, 30))
            else:
                temp_sol, removed = destroy_spatial(curr_sol, n_remove=random.randint(15, 40))
            candidate_sol = repair_solution(temp_sol, removed)
            
            cand_cnt = sum(len(r.orders) for r in candidate_sol)
            if cand_cnt != all_orders_count:
                continue 
            
            revert_info = ("LNS", curr_sol)
        else:
            op = random.choice(['swap', '2opt', 'relocate'])
            success, revert_info = apply_move(curr_sol, op)
            if not success: continue
            candidate_sol = curr_sol

        new_score, new_base, new_delay = get_penalized_cost(candidate_sol, penalty_weight)
        delta = new_score - curr_score
        
        if delta < 0 or random.random() < math.exp(-delta / max(T, 0.001)):
            curr_score = new_score
            curr_delay = new_delay
            if is_lns: curr_sol = candidate_sol 
            
            if new_delay == 0.0:
                final_cnt = sum(len(r.orders) for r in curr_sol)
                if final_cnt == all_orders_count:
                    if new_base < best_feasible_cost:
                        best_feasible_cost = new_base
                        best_feasible_sol = copy.deepcopy(curr_sol)
        else:
            if is_lns: curr_sol = revert_info[1]
            else: revert_move(revert_info)
        
        if i % 1000 == 0:
            penalty_weight = penalty_weight * 1.2 if curr_delay > 0 else max(0.5, penalty_weight * 0.9)
            curr_score, _, _ = get_penalized_cost(curr_sol, penalty_weight)
        T *= 0.9997

    return best_feasible_sol, best_feasible_cost

def load_data(inst_name):
    if not os.path.exists(inst_name): return None, None, None
    v_df = pd.read_csv(VEHICLES_FILE)
    families = [VehicleFamily(row) for _, row in v_df.iterrows()]
    i_df = pd.read_csv(inst_name)
    depot_row = i_df.iloc[0]
    depot_lat = depot_row['latitude']
    depot = Order(depot_row, depot_lat)
    depot.x = RHO * math.cos(math.radians(depot_lat)) * math.radians(depot.lon)
    depot.y = RHO * math.radians(depot.lat)
    orders = [Order(row, depot_lat) for _, row in i_df.iloc[1:].iterrows()]
    return families, orders, depot

def get_fleets(families, orders, n, top_n=20):
    iterable = itertools.combinations_with_replacement(families, n)
    valid = []
    w = sum(o.weight for o in orders)
    for mix in iterable:
        m = list(mix)
        if sum(f.max_capacity for f in m) >= w:
            cost = sum(f.rental_cost for f in m)
            valid.append((cost, m))
    valid.sort(key=lambda x: x[0])
    seen = set()
    final = []
    for c, m in valid:
        h = tuple(sorted([f.id for f in m]))
        if h not in seen:
            final.append(m)
            seen.add(h)
        if len(final) >= top_n: break
    return final

def solve_wrapper(args):
    fleet, orders, depot, iters, run_id, seed_file, families, mode = args
    random.seed(time.time() + run_id * 10000)
    
    init = None
    
    # POLISH LOGIC: Hybrid (50% use seed, 50% cold)
    if mode == 'POLISH' and seed_file and (run_id % 2 == 0):
        loaded = load_solution_csv(seed_file, families, orders, depot)
        if loaded:
            loaded_ids = sorted([r.family.id for r in loaded])
            current_ids = sorted([f.id for f in fleet])
            if loaded_ids == current_ids:
                init = loaded
    
    if init is None:
        routes = [Route(f, depot) for f in fleet]
        init = repair_solution(routes, list(orders))
        
    if sum(len(r.orders) for r in init) != len(orders):
        return None, float('inf')
        
    sol, cost = run_optimization(init, iters, len(orders))
    return sol, cost

def main():
    print("==================================================")
    print("   CALIFRAIS SOLVER V41: TURBO CASCADE (NUMBA)    ")
    print("==================================================")
    
    num_workers = 15 # Tuned for your 16 cores
    
    for key, conf in TARGET_CONFIG.items():
        inst_name = conf.get('filename', key) 
        if not os.path.exists(inst_name): continue

        print(f"\n>>> PROCESSING {key} | N={conf['n']} | Mode: {conf.get('mode', 'SEARCH')}")
        families, orders, depot = load_data(inst_name)
        if not families: continue
        
        fleets = get_fleets(families, orders, conf['n'], top_n=20)
        
        seed_file = SEEDS.get(inst_name)
        if seed_file and not os.path.exists(seed_file): seed_file = None
        
        for target_idx in conf['fleet_indices']:
            if target_idx >= len(fleets): continue
            
            fleet = fleets[target_idx]
            rental = sum(f.rental_cost for f in fleet)
            print(f"    >>> TARGETING FLEET INDEX {target_idx} (Rental {rental:.0f}) | Seed: {seed_file if seed_file else 'NONE'}")
            
            runs = 15
            iters = 500000 # Increased iters due to 2.2x speedup
            
            tasks = [(fleet, orders, depot, iters, r, seed_file, families, conf.get('mode', 'SEARCH')) for r in range(runs)]
            
            fleet_best_cost = float('inf')
            fleet_best_sol = None
            
            start_t = time.time()
            
            with multiprocessing.Pool(processes=num_workers) as pool:
                for sol, cost in pool.imap_unordered(solve_wrapper, tasks):
                    if sol is not None and cost < fleet_best_cost:
                        fleet_best_cost = cost
                        fleet_best_sol = sol
                        print(f"      *** NEW RECORD: {fleet_best_cost:.2f} ***")
                        f_suffix = f"{OUTPUT_PREFIX}_{inst_name[-6:-4]}_f{target_idx}.csv"
                        save_solution(fleet_best_sol, f_suffix)
            
            elapsed = time.time() - start_t
            print(f"    [DONE Fleet {target_idx}] Best: {fleet_best_cost:.2f} | Time: {elapsed:.1f}s")

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()