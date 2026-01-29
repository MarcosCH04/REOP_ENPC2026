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
INSTANCE_RANGE = range(1, 2)
NUM_RUNS_PER_INSTANCE = 5
MAX_ITERATIONS = 60000         # Even more iterations (Or-Opt is fast)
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
        self._cached_cost = None 

    def add_order(self, order):
        self.orders.append(order)
        self.total_weight += order.weight
        self._cached_cost = None

    def calculate_metrics(self):
        if self._cached_cost is not None: return True, self._cached_cost
        if self.total_weight > self.family.max_capacity: return False, float('inf')

        current_time = 0.0 
        current_loc = self.depot
        total_manhattan = 0.0
        coords = []
        
        for order in self.orders:
            dist = abs(current_loc.x - order.x) + abs(current_loc.y - order.y)
            total_manhattan += dist
            
            ref_time = (dist / self.family.speed) + self.family.parking_time
            gamma = self.family.get_traffic_factor(current_time)
            travel_time = ref_time * gamma
            
            arrival_time = current_time + travel_time
            if arrival_time > order.window_end: return False, float('inf')
            
            start_service = max(arrival_time, order.window_start)
            current_time = start_service + order.duration
            current_loc = order
            coords.append((order.x, order.y))
            
        total_manhattan += abs(current_loc.x - self.depot.x) + abs(current_loc.y - self.depot.y)
        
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
            
        total_cost = c_rental + c_fuel + c_radius
        self._cached_cost = total_cost 
        return True, total_cost

    def is_feasible(self):
        valid, _ = self.calculate_metrics()
        return valid

    def get_costs(self):
        _, cost = self.calculate_metrics()
        return cost
    
    def invalidate_cache(self):
        self._cached_cost = None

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

def get_top_fleet_mixes(families, orders, top_n=5):
    total_weight = sum(o.weight for o in orders)
    valid_mixes = []
    
    if len(orders) < 80:
        ranges = [range(6) for _ in families]
        iterable = itertools.product(*ranges)
    else:
        ranges = []
        for f in families:
            max_for_this = int(math.ceil(total_weight / f.max_capacity)) + 1
            ranges.append(range(min(12, max_for_this)))
        iterable = itertools.product(*ranges)

    count = 0
    limit = 60000 
    for counts in iterable:
        count += 1
        if count > limit: break
        if sum(counts) == 0: continue
        cap = sum(cnt * f.max_capacity for cnt, f in zip(counts, families))
        if cap >= total_weight and cap < total_weight * 4.0: 
            cost = sum(cnt * f.rental_cost for cnt, f in zip(counts, families))
            mix = []
            for i, cnt in enumerate(counts): mix.extend([families[i]] * cnt)
            mix.sort(key=lambda f: f.max_capacity, reverse=True)
            valid_mixes.append((cost, mix))
    valid_mixes.sort(key=lambda x: x[0])
    
    unique_mixes = []
    seen_hashes = set()
    for cost, mix in valid_mixes:
        counts = tuple(sorted([f.id for f in mix]))
        if counts not in seen_hashes:
            unique_mixes.append(mix)
            seen_hashes.add(counts)
        if len(unique_mixes) >= top_n: break
    if not unique_mixes:
        return [sorted(families, key=lambda f: f.rental_cost/f.max_capacity) * 20]
    return unique_mixes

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

# --- ADVANCED OPERATORS ---

def apply_relocate(solution):
    """Modified V20: Allows Intra-Route Relocate (moving within same truck)."""
    if len(solution) < 1: return None, None
    
    src_idx = random.randrange(len(solution))
    src_route = solution[src_idx]
    if len(src_route.orders) < 2: return None, None # Need at least 2 to move
    
    o_idx = random.randrange(len(src_route.orders))
    order = src_route.orders[o_idx]
    
    # Try 5 random destination routes (can be self)
    for _ in range(5):
        dst_idx = random.randrange(len(solution))
        dst_route = solution[dst_idx]
        
        # If different routes, check capacity
        if src_idx != dst_idx:
            if dst_route.total_weight + order.weight > dst_route.family.max_capacity: continue
        
        # Remove from source
        src_route.orders.pop(o_idx)
        src_route.total_weight -= order.weight
        src_route.invalidate_cache()
        
        # Insertion logic
        best_pos = -1
        best_cost = float('inf')
        
        # Scan insertion points
        # If src==dst, we just removed it, so len is N-1. We can insert at N positions.
        for ins_idx in range(len(dst_route.orders) + 1):
            # Skip if inserting back into exact same spot (no op)
            if src_idx == dst_idx and ins_idx == o_idx: continue
            
            dst_route.orders.insert(ins_idx, order)
            dst_route.total_weight += order.weight
            dst_route.invalidate_cache()
            
            valid, cost = dst_route.calculate_metrics()
            if valid and cost < best_cost:
                best_cost = cost
                best_pos = ins_idx
                
            dst_route.orders.pop(ins_idx)
            dst_route.total_weight -= order.weight
            dst_route.invalidate_cache()
            
        if best_pos != -1:
            dst_route.orders.insert(best_pos, order)
            dst_route.total_weight += order.weight
            dst_route.invalidate_cache()
            
            # Check src feasibility (if different)
            if src_idx == dst_idx or src_route.is_feasible():
                return True, ('relocate', src_route, dst_route, o_idx, best_pos, order)
            else:
                dst_route.orders.pop(best_pos)
                dst_route.total_weight -= order.weight
                dst_route.invalidate_cache()
        
        # Put back in source to retry loop or exit
        src_route.orders.insert(o_idx, order)
        src_route.total_weight += order.weight
        src_route.invalidate_cache()
        
    return None, None

def revert_relocate(info):
    _, src_route, dst_route, src_idx, dst_idx, order = info
    dst_route.orders.pop(dst_idx)
    dst_route.total_weight -= order.weight
    dst_route.invalidate_cache()
    src_route.orders.insert(src_idx, order)
    src_route.total_weight += order.weight
    src_route.invalidate_cache()

def apply_or_opt(solution):
    """V20 New Operator: Moves a chain of 2 or 3 customers to a new position."""
    if len(solution) < 1: return None, None
    
    src_idx = random.randrange(len(solution))
    src_route = solution[src_idx]
    n = len(src_route.orders)
    if n < 4: return None, None
    
    # Pick segment length 2 or 3
    seg_len = random.choice([2, 3])
    if n < seg_len + 1: return None, None
    
    # Pick start index
    start_i = random.randint(0, n - seg_len)
    segment = src_route.orders[start_i : start_i + seg_len]
    seg_weight = sum(o.weight for o in segment)
    
    # Remove segment
    del src_route.orders[start_i : start_i + seg_len]
    src_route.total_weight -= seg_weight
    src_route.invalidate_cache()
    
    # Try to insert in random route (can be self)
    # Just try 1 attempt for speed
    dst_idx = random.randrange(len(solution))
    dst_route = solution[dst_idx]
    
    if src_idx != dst_idx:
        if dst_route.total_weight + seg_weight > dst_route.family.max_capacity:
            # Revert immediately
            src_route.orders[start_i:start_i] = segment
            src_route.total_weight += seg_weight
            src_route.invalidate_cache()
            return None, None
            
    # Try random insertion point
    ins_idx = random.randint(0, len(dst_route.orders))
    
    dst_route.orders[ins_idx:ins_idx] = segment
    dst_route.total_weight += seg_weight
    dst_route.invalidate_cache()
    
    if src_route.is_feasible() and (src_idx == dst_idx or dst_route.is_feasible()):
        return True, ('or_opt', src_route, dst_route, start_i, ins_idx, segment, seg_len)
    else:
        # Revert
        del dst_route.orders[ins_idx : ins_idx + seg_len]
        dst_route.total_weight -= seg_weight
        dst_route.invalidate_cache()
        
        src_route.orders[start_i:start_i] = segment
        src_route.total_weight += seg_weight
        src_route.invalidate_cache()
        return None, None

def revert_or_opt(info):
    _, src_route, dst_route, start_i, ins_idx, segment, seg_len = info
    # Remove from dest
    del dst_route.orders[ins_idx : ins_idx + seg_len]
    dst_route.total_weight -= sum(o.weight for o in segment)
    dst_route.invalidate_cache()
    # Add back to source
    src_route.orders[start_i:start_i] = segment
    src_route.total_weight += sum(o.weight for o in segment)
    src_route.invalidate_cache()

def apply_swap(solution):
    if len(solution) < 2: return None, None
    idxs = random.sample(range(len(solution)), 2)
    r1, r2 = solution[idxs[0]], solution[idxs[1]]
    if not r1.orders or not r2.orders: return None, None
    i1 = random.randrange(len(r1.orders))
    i2 = random.randrange(len(r2.orders))
    o1, o2 = r1.orders[i1], r2.orders[i2]
    
    if r1.total_weight - o1.weight + o2.weight > r1.family.max_capacity: return None, None
    if r2.total_weight - o2.weight + o1.weight > r2.family.max_capacity: return None, None
    
    r1.orders[i1] = o2; r1.total_weight += (o2.weight - o1.weight); r1.invalidate_cache()
    r2.orders[i2] = o1; r2.total_weight += (o1.weight - o2.weight); r2.invalidate_cache()
    
    if r1.is_feasible() and r2.is_feasible():
        return True, ('swap', r1, r2, i1, i2, o1, o2)
    else:
        r1.orders[i1] = o1; r1.total_weight += (o1.weight - o2.weight); r1.invalidate_cache()
        r2.orders[i2] = o2; r2.total_weight += (o2.weight - o1.weight); r2.invalidate_cache()
        return None, None

def revert_swap(info):
    _, r1, r2, i1, i2, o1, o2 = info
    r1.orders[i1] = o1; r1.total_weight += (o1.weight - o2.weight); r1.invalidate_cache()
    r2.orders[i2] = o2; r2.total_weight += (o2.weight - o1.weight); r2.invalidate_cache()

def apply_2opt(solution):
    r_idx = random.randrange(len(solution))
    route = solution[r_idx]
    if len(route.orders) < 3: return None, None
    i = random.randint(0, len(route.orders)-2)
    j = random.randint(i+1, len(route.orders))
    original_orders = list(route.orders)
    route.orders[i:j] = reversed(route.orders[i:j])
    route.invalidate_cache()
    if route.is_feasible():
        return True, ('2opt', route, original_orders)
    else:
        route.orders = original_orders
        route.invalidate_cache()
        return None, None

def revert_2opt(info):
    _, route, original_orders = info
    route.orders = original_orders
    route.invalidate_cache()

def smart_kick(solution):
    cand = [Route(r.family, r.depot) for r in solution]
    for s, d in zip(solution, cand): d.orders = list(s.orders); d.total_weight = s.total_weight
    
    swaps_done = 0
    attempts = 0
    while swaps_done < 4 and attempts < 40:
        attempts += 1
        success, _ = apply_swap(cand) 
        if success: swaps_done += 1
            
    return cand

def run_optimization(initial_solution, output_file, max_iter, global_best):
    curr_sol = initial_solution
    curr_cost = sum(r.get_costs() for r in curr_sol)
    best_cost = curr_cost
    best_sol = curr_sol 
    
    if best_cost < global_best:
        global_best = best_cost
        tosave = [Route(r.family, r.depot) for r in curr_sol]
        for s, d in zip(curr_sol, tosave): d.orders = list(s.orders)
        save_solution(tosave, output_file)

    T = curr_cost * 0.1
    stagnation = 0
    
    for i in range(1, max_iter + 1):
        cand_sol = curr_sol
        moved = False
        
        # --- STAGNATION KICK ---
        if stagnation > 250:
            cand_sol = smart_kick(curr_sol)
            c_cost = sum(r.get_costs() for r in cand_sol)
            if c_cost != float('inf'):
                curr_sol = cand_sol
                curr_cost = c_cost
                T = curr_cost * 0.05 
                stagnation = 0
                continue 

        # --- OPERATORS ---
        rand = random.random()
        # V20 Logic: If single truck, force intra-route moves (Relocate/Or-Opt/2-Opt)
        if len(curr_sol) == 1:
            r_op = random.random()
            if r_op < 0.4: success, revert_info = apply_relocate(curr_sol)
            elif r_op < 0.7: success, revert_info = apply_or_opt(curr_sol)
            else: success, revert_info = apply_2opt(curr_sol)
        else:
            if rand < 0.5:
                if random.random() < 0.5: success, revert_info = apply_relocate(curr_sol)
                else: success, revert_info = apply_swap(curr_sol)
            else:
                if random.random() < 0.5: success, revert_info = apply_or_opt(curr_sol)
                else: success, revert_info = apply_2opt(curr_sol)
            
        if not success: continue
        
        c_cost = sum(r.get_costs() for r in cand_sol)
        if c_cost == float('inf'): continue
        
        delta = c_cost - curr_cost
        if delta < 0 or random.random() < math.exp(-delta/max(T, 0.001)):
            curr_sol = cand_sol
            curr_cost = c_cost
            if curr_cost < best_cost:
                best_cost = curr_cost
                stagnation = 0
                if best_cost < global_best:
                    global_best = best_cost
                    print(f"    *** NEW RECORD: {global_best:.2f} ***")
                    tosave = [Route(r.family, r.depot) for r in curr_sol]
                    for s, d in zip(curr_sol, tosave): d.orders = list(s.orders)
                    save_solution(tosave, output_file)
            else:
                stagnation += 1
        else:
            # Revert
            op_type = revert_info[0]
            if op_type == 'relocate': revert_relocate(revert_info)
            elif op_type == 'swap': revert_swap(revert_info)
            elif op_type == '2opt': revert_2opt(revert_info)
            elif op_type == 'or_opt': revert_or_opt(revert_info)
            stagnation += 1
        
        T *= 0.9995
    return best_sol, global_best

def main():
    print("===========================================")
    print("   CALIFRAIS SOLVER V20 (OR-OPT)   ")
    print("===========================================")
    
    report = []
    
    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        out_name = f"{OUTPUT_PREFIX}_{idx:02d}.csv"
        print(f"\n>>> PROCESSING {inst_name} ...")
        
        families, orders, depot = load_instance_data(inst_name)
        if not families: continue
            
        start_t = time.time()
        top_fleets = get_top_fleet_mixes(families, orders, top_n=5)
        print(f"    Testing {len(top_fleets)} fleet configurations...")
        
        g_best = float('inf')
        
        for f_idx, fleet in enumerate(top_fleets):
            fleet_ids = [f.id for f in fleet]
            rental = sum(f.rental_cost for f in fleet)
            print(f"    [Config {f_idx+1}] Trucks: {fleet_ids} | Rental: {rental:.2f}")
            
            for run in range(1, NUM_RUNS_PER_INSTANCE + 1):
                use_sort = (run == 1)
                init = generate_feasible_solution(fleet, orders, depot, sort_by_window=use_sort)
                if sum(r.get_costs() for r in init) == float('inf'):
                     init = generate_feasible_solution(fleet, orders, depot, sort_by_window=False)
                
                run_init = [Route(r.family, r.depot) for r in init]
                for s, d in zip(init, run_init): d.orders = list(s.orders); d.total_weight = s.total_weight
                
                final, g_best = run_optimization(run_init, out_name, MAX_ITERATIONS, g_best)
            
        elapsed = time.time() - start_t
        report.append((inst_name, g_best, elapsed))
        print(f"    [DONE] Best: {g_best:.2f} | Time: {elapsed:.1f}s")

    print("\nFINAL REPORT:")
    for name, cost, t in report:
        print(f"{name:<15} | {cost:<10.2f} | {t:<6.1f}s")

if __name__ == "__main__":
    main()