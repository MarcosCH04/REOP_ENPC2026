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

# --- CONFIGURATION ---
VEHICLES_FILE = 'vehicles.csv'
INSTANCE_RANGE = range(1, 11)
OUTPUT_PREFIX = "solution"

# --- TARGETS BASED ON LEADERBOARD ANALYSIS ---
# We force the solver to look for these fleet sizes.
# For hard instances (7-10), we set N lower than what you found in V31.
TARGET_N = {
    # 'instance_01.csv': 1,  # SKIPPED: Rival score suspicious
    # 'instance_02.csv': 2,  # WON
    # 'instance_03.csv': 4,  # WON
    # 'instance_04.csv': 5,  # WON
    'instance_05.csv': 7,    # Target: Close gap (Try top_n=10)
    'instance_06.csv': 9,    # Target: Close gap (Try top_n=10)
    'instance_07.csv': 12,   # Target: Deep Polish
    'instance_08.csv': 16,   # Target: Force N=16
    'instance_09.csv': 23,   # Target: Force N=23 (Huge savings)
    'instance_10.csv': 30,   # Target: Force N=30 (Huge savings)
}

# Best known scores from the leaderboard
RIVAL_COSTS = {
    'instance_01.csv': 444.39,
    'instance_02.csv': 780.68,
    'instance_03.csv': 1339.33,
    'instance_04.csv': 1898.76,
    'instance_05.csv': 2348.67,
    'instance_06.csv': 3092.94,
    'instance_07.csv': 4016.42,
    'instance_08.csv': 5535.52,
    'instance_09.csv': 6647.91,
    'instance_10.csv': 8596.92,
}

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

# --- LNS & OPTIMIZATION FUNCTIONS ---

def destroy_solution(solution, n_remove=15):
    """RUIN: Randomly remove n orders from the solution."""
    new_sol = [Route(r.family, r.depot) for r in solution]
    for i, r in enumerate(solution):
        new_sol[i].orders = list(r.orders) 
        new_sol[i].total_weight = r.total_weight
        
    all_assigned = []
    for r_idx, r in enumerate(new_sol):
        for o_idx, order in enumerate(r.orders):
            all_assigned.append((r_idx, o_idx))
            
    if len(all_assigned) < n_remove:
        n_remove = len(all_assigned)

    # Random destruction
    to_remove = random.sample(all_assigned, n_remove)
    to_remove.sort(key=lambda x: (x[0], x[1]), reverse=True)
    
    removed_orders = []
    for r_idx, o_idx in to_remove:
        order = new_sol[r_idx].orders.pop(o_idx)
        new_sol[r_idx].total_weight -= order.weight
        removed_orders.append(order)
        new_sol[r_idx].invalidate_cache()
        
    return new_sol, removed_orders

def repair_solution(solution, unassigned):
    """RECREATE: Re-insert orders using Greedy Regret."""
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
                        
                if best_r_pos != -1:
                    costs.append((best_r_cost, r_idx, best_r_pos))
            
            costs.sort(key=lambda x: x[0])
            
            if not costs:
                # If infeasible, put back at end to try later or fail
                break
                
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
        else:
            # Cannot insert remaining orders - solution invalid
            break
            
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

def destroy_spatial(solution, n_remove=15):
    """
    SPATIAL RUIN: Remove orders that are geographically close to each other.
    This helps the solver 're-cluster' neighborhoods to minimize Radius Cost.
    """
    # 1. Clone solution
    new_sol = [Route(r.family, r.depot) for r in solution]
    for i, r in enumerate(solution):
        new_sol[i].orders = list(r.orders) 
        new_sol[i].total_weight = r.total_weight

    # 2. Collect all assigned orders with their coordinates
    all_assigned = [] # (r_idx, o_idx, x, y)
    for r_idx, r in enumerate(new_sol):
        for o_idx, order in enumerate(r.orders):
            all_assigned.append({'r': r_idx, 'o': o_idx, 'x': order.x, 'y': order.y, 'obj': order})
            
    if len(all_assigned) < n_remove:
        return new_sol, []

    # 3. Pick a random 'seed' order
    seed = random.choice(all_assigned)
    seed_x, seed_y = seed['x'], seed['y']

    # 4. Calculate distances from seed to all other orders
    # Euclidean is fine here for clustering
    for item in all_assigned:
        dx = item['x'] - seed_x
        dy = item['y'] - seed_y
        item['dist'] = dx*dx + dy*dy
        
    # 5. Sort by distance and pick the closest ones
    all_assigned.sort(key=lambda x: x['dist'])
    to_remove = all_assigned[:n_remove]
    
    # 6. Remove them (sort by reverse index to avoid popping errors)
    # We need to group by route to handle indices correctly
    to_remove_indices = [] # (r_idx, o_idx)
    for item in to_remove:
        to_remove_indices.append((item['r'], item['o']))
        
    to_remove_indices.sort(key=lambda x: (x[0], x[1]), reverse=True)
    
    removed_orders = []
    for r_idx, o_idx in to_remove_indices:
        order = new_sol[r_idx].orders.pop(o_idx)
        new_sol[r_idx].total_weight -= order.weight
        removed_orders.append(order)
        new_sol[r_idx].invalidate_cache()
        
    return new_sol, removed_orders

def run_optimization(initial_solution, max_iter):
    curr_sol = initial_solution
    penalty_weight = 0.5 
    curr_score, curr_base, curr_delay = get_penalized_cost(curr_sol, penalty_weight)
    
    best_feasible_sol = None
    best_feasible_cost = float('inf')
    
    if curr_delay == 0.0:
        best_feasible_cost = curr_base
        best_feasible_sol = copy.deepcopy(curr_sol)

    T = curr_score * 0.05
    
    for i in range(max_iter):
        # LNS Step
        is_lns = (i % 500 == 0) or (random.random() < 0.02) # Increased freq slightly
        
        if is_lns:
            # MIX STRATEGY: 50% Random Ruin, 50% Spatial Ruin
            if random.random() < 0.5:
                temp_sol, removed = destroy_solution(curr_sol, n_remove=random.randint(10, 30))
            else:
                # NEW TRICK
                temp_sol, removed = destroy_spatial(curr_sol, n_remove=random.randint(15, 40))
                
            candidate_sol = repair_solution(temp_sol, removed)
            revert_info = ("LNS", curr_sol)
        else:
            op = random.choice(['relocate', 'swap', '2opt', 'or_opt'])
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
                if new_base < best_feasible_cost:
                    best_feasible_cost = new_base
                    best_feasible_sol = copy.deepcopy(curr_sol)
        else:
            if is_lns: curr_sol = revert_info[1]
            else: revert_move(revert_info)

        if i % 1000 == 0:
            if curr_delay > 0: penalty_weight *= 1.2
            else: penalty_weight = max(0.5, penalty_weight * 0.9)
            curr_score, _, _ = get_penalized_cost(curr_sol, penalty_weight)
            
        T *= 0.9997

    return best_feasible_sol, best_feasible_cost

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

def get_fleets_for_n_trucks(families, orders, n_target, top_n=3):
    total_weight = sum(o.weight for o in orders)
    candidates = []
    iterable = itertools.combinations_with_replacement(families, n_target)
    valid_mixes = []
    for mix_tuple in iterable:
        mix = list(mix_tuple)
        cap = sum(f.max_capacity for f in mix)
        if cap >= total_weight:
            cost = sum(f.rental_cost for f in mix)
            mix.sort(key=lambda f: f.max_capacity, reverse=True)
            valid_mixes.append((cost, mix))
    valid_mixes.sort(key=lambda x: x[0])
    seen_hashes = set()
    for cost, mix in valid_mixes:
        h = tuple(sorted([f.id for f in mix]))
        if h not in seen_hashes:
            candidates.append(mix)
            seen_hashes.add(h)
        if len(candidates) >= top_n: break
    return candidates

def generate_regret_solution(fleet_mix, orders, depot):
    routes = [Route(fam, depot) for fam in fleet_mix]
    unassigned = list(orders)
    random.shuffle(unassigned)
    return repair_solution(routes, unassigned)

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

# --- PARALLEL EXECUTION WRAPPER ---

def solve_run_wrapper(args):
    fleet, orders, depot, iterations, run_id = args
    random.seed(time.time() + run_id * 12345)
    init_sol = generate_regret_solution(fleet, orders, depot)
    best_sol, best_cost = run_optimization(init_sol, iterations)
    return (best_sol, best_cost)

def main():
    print("==============================================")
    print("   CALIFRAIS SOLVER V33 (SPATIAL SPECIALIST)  ")
    print("==============================================")
    
    num_workers = max(1, multiprocessing.cpu_count() - 1)
    
    # CONFIGURATION:
    # We now trust N and Fleet Mix 1 for the mid-range.
    # We still search for 8, 9, 10.
    TARGET_CONFIG = {
        'instance_05.csv': {'n': 7,  'mode': 'POLISH'},
        'instance_06.csv': {'n': 9,  'mode': 'POLISH'},
        'instance_07.csv': {'n': 12, 'mode': 'POLISH'},
        'instance_08.csv': {'n': 16, 'mode': 'SEARCH'},
        'instance_09.csv': {'n': 23, 'mode': 'SEARCH'},
        'instance_10.csv': {'n': 30, 'mode': 'SEARCH'},
    }

    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        out_name = f"{OUTPUT_PREFIX}_{idx:02d}.csv"
        
        if inst_name not in TARGET_CONFIG: continue
        
        conf = TARGET_CONFIG[inst_name]
        target_n = conf['n']
        mode = conf['mode']
        
        print(f"\n>>> PROCESSING {inst_name} | Mode: {mode} | N={target_n}")

        families, orders, depot = load_instance_data(inst_name)
        if not families: continue
        
        # 1. Get Fleets
        # If POLISH, we only take the #1 cheapest fleet.
        # If SEARCH, we take top 10 to find a hidden gem.
        top_n = 1 if mode == 'POLISH' else 10
        fleets = get_fleets_for_n_trucks(families, orders, target_n, top_n=top_n)
        
        global_best_cost = float('inf')
        
        for f_idx, fleet in enumerate(fleets):
            # If Polishing, we only run once (the best fleet), so we dump ALL cores into it.
            # If Searching, we split effort.
            
            if mode == 'POLISH':
                runs = 32         # Massive parallel attempt
                iters = 300000    # Deep polish
            else:
                runs = 8          # Quick check per fleet
                iters = 100000    # Fast fail
            
            print(f"    Fleet {f_idx+1}/{len(fleets)} | Runs: {runs} | Iters: {iters}")
            
            tasks = []
            for r in range(runs):
                tasks.append((fleet, orders, depot, iters, r))
                
            with multiprocessing.Pool(processes=num_workers) as pool:
                results = pool.map(solve_run_wrapper, tasks)
            
            for sol, cost in results:
                if sol is not None and cost < global_best_cost:
                    global_best_cost = cost
                    print(f"      *** NEW RECORD: {global_best_cost:.2f} ***")
                    save_solution(sol, out_name)
                    
            # If we are in Polish mode, we are done after the first fleet (Mix 1)
            if mode == 'POLISH':
                print("    [POLISH COMPLETE] Moving to next instance.")
                break
            
if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()