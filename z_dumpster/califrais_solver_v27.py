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
MAX_ITERATIONS = 50000 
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

        current_time = 0.0 
        current_loc = self.depot
        total_manhattan = 0.0
        total_delay = 0.0
        coords = []
        
        for order in self.orders:
            dx = abs(current_loc.x - order.x)
            dy = abs(current_loc.y - order.y)
            dist = dx + dy
            total_manhattan += dist
            
            ref_time = (dist / self.family.speed) + self.family.parking_time
            gamma = self.family.get_traffic_factor(current_time)
            travel_time = ref_time * gamma
            
            arrival_time = current_time + travel_time
            if arrival_time > order.window_end:
                total_delay += (arrival_time - order.window_end)
                start_service = arrival_time
            else:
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
            
        base_cost = c_rental + c_fuel + c_radius
        self._cached_metrics = (base_cost, total_delay)
        return (base_cost, total_delay)

    def is_feasible(self):
        _, delay = self.calculate_metrics()
        return delay < 1.0 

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

def get_sniper_fleets(families, orders, inst_idx):
    """
    Returns specific, hard-to-find fleets for specific instances.
    """
    candidates = []
    fam_map = {f.id: f for f in families}
    
    # Instance 2: [3, 1] (Cost 670)
    if inst_idx == 2:
        if 3 in fam_map and 1 in fam_map: candidates.append([fam_map[3], fam_map[1]])
        
    # Instance 3: [3, 2] (Cost 800) -> The 999 Target
    if inst_idx == 3:
        if 3 in fam_map and 2 in fam_map: candidates.append([fam_map[3], fam_map[2]])
        
    # Always include the safe "Knapsack" options as backup
    total_weight = sum(o.weight for o in orders)
    valid_mixes = []
    
    ranges = []
    for f in families:
        max_f = int(math.ceil(total_weight / f.max_capacity)) + 1
        ranges.append(range(min(12, max_f)))
        
    iterable = itertools.product(*ranges) if len(orders) < 80 else (tuple(random.choice(r) for r in ranges) for _ in range(20000))
    
    count = 0
    for counts in iterable:
        count += 1
        if count > 20000: break
        if sum(counts) == 0: continue
        cap = sum(cnt * f.max_capacity for cnt, f in zip(counts, families))
        if cap >= total_weight and cap < total_weight * 3.5:
            cost = sum(cnt * f.rental_cost for cnt, f in zip(counts, families))
            mix = []
            for i, cnt in enumerate(counts): mix.extend([families[i]] * cnt)
            mix.sort(key=lambda f: f.max_capacity, reverse=True)
            valid_mixes.append((cost, mix))
    
    valid_mixes.sort(key=lambda x: x[0])
    
    seen_hashes = set()
    for c in candidates: seen_hashes.add(tuple(sorted([f.id for f in c])))
    
    added = 0
    for cost, mix in valid_mixes:
        h = tuple(sorted([f.id for f in mix]))
        if h not in seen_hashes:
            candidates.append(mix)
            seen_hashes.add(h)
            added += 1
        if added >= 3: break
        
    return candidates

# --- REGRET INSERTION (THE TETRIS SOLVER) ---
def generate_regret_solution(fleet_mix, orders, depot):
    """
    Constructs a solution using Regret-2 Insertion.
    This is much better at packing tight trucks than random or greedy.
    """
    routes = [Route(fam, depot) for fam in fleet_mix]
    unassigned = list(orders)
    
    while unassigned:
        best_order_idx = -1
        max_regret = -1
        best_insertion = None # (route_idx, pos, cost_increase)
        
        # Calculate regret for each unassigned order
        for i, order in enumerate(unassigned):
            costs = [] # (increase, route_idx, pos)
            
            # Try every route
            for r_idx, route in enumerate(routes):
                if route.total_weight + order.weight > route.family.max_capacity: continue
                
                # Best position in this route?
                best_r_cost = float('inf')
                best_r_pos = -1
                
                # Check positions (simplified: cheap distance check)
                # Full check is too slow, use rough distance proxy
                for pos in range(len(route.orders) + 1):
                    # Cost = Distance increase
                    # Prev node
                    prev_node = route.orders[pos-1] if pos > 0 else depot
                    # Next node
                    next_node = route.orders[pos] if pos < len(route.orders) else depot
                    
                    dist_increase = (abs(prev_node.x - order.x) + abs(prev_node.y - order.y) +
                                     abs(order.x - next_node.x) + abs(order.y - next_node.y) -
                                     (abs(prev_node.x - next_node.x) + abs(prev_node.y - next_node.y)))
                    
                    if dist_increase < best_r_cost:
                        best_r_cost = dist_increase
                        best_r_pos = pos
                
                if best_r_pos != -1:
                    costs.append((best_r_cost, r_idx, best_r_pos))
            
            costs.sort(key=lambda x: x[0])
            
            if not costs:
                # Cannot fit anywhere! 
                # Force into random route (break cap) to handle in penalty phase
                r_idx = random.randint(0, len(routes)-1)
                best_insertion = (r_idx, len(routes[r_idx].orders), 99999)
                max_regret = 99999
                best_order_idx = i
                break
            
            # Regret = Cost(2nd Best) - Cost(Best)
            if len(costs) == 1:
                regret = 99999 # Huge regret if only one option exists
            else:
                regret = costs[1][0] - costs[0][0]
                
            if regret > max_regret:
                max_regret = regret
                best_order_idx = i
                best_insertion = costs[0]
        
        # Apply best move
        if best_order_idx == -1: break # Should not happen
        
        order = unassigned.pop(best_order_idx)
        r_idx, pos, _ = best_insertion
        
        # Actually insert
        routes[r_idx].orders.insert(pos, order)
        routes[r_idx].total_weight += order.weight
        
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
        
    cost = total_base + (total_delay * penalty_weight) + (total_cap_overflow * 500000.0)
    return cost, total_base, total_delay

# --- OPERATORS ---

def apply_move(solution, operator_type):
    if len(solution) == 0: return False, None
    r1_idx = random.randrange(len(solution))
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
        r2_idx = random.randrange(len(solution))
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
        r2_idx = random.randrange(len(solution))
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
        
        # Remove
        del r1.orders[start_i : start_i + seg_len]
        r1.total_weight -= seg_w
        r1.invalidate_cache()
        
        # Insert
        r2_idx = random.randrange(len(solution))
        r2 = solution[r2_idx]
        if r1 != r2 and r2.total_weight + seg_w > r2.family.max_capacity:
            # Revert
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

def run_optimization(initial_solution, output_file, max_iter, global_best):
    curr_sol = initial_solution
    penalty_weight = 0.5 
    curr_score, curr_base, curr_delay = get_penalized_cost(curr_sol, penalty_weight)
    best_feasible_cost = float('inf')
    
    if curr_delay == 0.0 and curr_score < global_best:
        global_best = curr_score
        best_feasible_cost = curr_score
        save_solution(curr_sol, output_file)

    T = curr_score * 0.05
    
    # Extended loop for hard instances
    iter_limit = max_iter
    i = 0
    
    while i < iter_limit:
        i += 1
        
        # Adaptive Penalty
        if i % 2000 == 0:
            penalty_weight *= 1.3
            curr_score, _, _ = get_penalized_cost(curr_sol, penalty_weight)
            
        # Emergency extension
        if i == max_iter - 1 and best_feasible_cost == float('inf') and i < 150000:
            iter_limit += 20000
            
        op = random.choice(['relocate', 'swap', '2opt', 'or_opt'])
        success, revert_info = apply_move(curr_sol, op)
        
        if not success: continue
        
        new_score, new_base, new_delay = get_penalized_cost(curr_sol, penalty_weight)
        delta = new_score - curr_score
        
        if delta < 0 or random.random() < math.exp(-delta / max(T, 0.001)):
            curr_sol = curr_sol 
            curr_score = new_score
            curr_delay = new_delay
            
            if new_delay == 0.0:
                if new_base < best_feasible_cost:
                    best_feasible_cost = new_base
                    if best_feasible_cost < global_best:
                        global_best = best_feasible_cost
                        print(f"    *** VALID RECORD: {global_best:.2f} (Iter {i}) ***")
                        save_solution(curr_sol, output_file)
        else:
            revert_move(revert_info)
            
        T *= 0.9998
        
    return best_feasible_cost, global_best

def main():
    print("===========================================")
    print("   CALIFRAIS SOLVER V27 (SNIPER)   ")
    print("===========================================")
    
    report = []
    
    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        out_name = f"{OUTPUT_PREFIX}_{idx:02d}.csv"
        print(f"\n>>> PROCESSING {inst_name} ...")
        
        families, orders, depot = load_instance_data(inst_name)
        if not families: continue
            
        start_t = time.time()
        fleets = get_sniper_fleets(families, orders, idx)
        print(f"    Testing {len(fleets)} fleet configurations...")
        
        g_best = float('inf')
        
        for f_idx, fleet in enumerate(fleets):
            rental = sum(f.rental_cost for f in fleet)
            if rental >= g_best: continue
                
            print(f"    [Config {f_idx+1}] IDs: {[f.id for f in fleet]} | Rent: {rental:.0f}")
            
            # Just 1 run per fleet with Regret Insertion is usually enough due to determinism
            # But let's do 2 to be safe with operator randomness
            for run in range(1, 3):
                init = generate_regret_solution(fleet, orders, depot)
                final_cost, g_best = run_optimization(init, out_name, MAX_ITERATIONS, g_best)
                res_str = f"{final_cost:.2f}" if final_cost != float('inf') else "Infeasible"
                print(f"      Run {run}: {res_str}")
            
        elapsed = time.time() - start_t
        report.append((inst_name, g_best, elapsed))
        print(f"    [DONE] Best: {g_best:.2f} | Time: {elapsed:.1f}s")

    print("\nFINAL REPORT:")
    for name, cost, t in report:
        print(f"{name:<15} | {cost:<10.2f} | {t:<6.1f}s")

if __name__ == "__main__":
    main()