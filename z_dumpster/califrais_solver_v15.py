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
NUM_RUNS_PER_INSTANCE = 5
MAX_ITERATIONS = 20000         # INCREASED: We are faster now!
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
        gamma = 0.0
        # Manual unroll for speed
        gamma += self.alpha[0] # cos(0) = 1
        # n=1
        term1 = OMEGA * t
        gamma += self.alpha[1] * math.cos(term1) + self.beta[1] * math.sin(term1)
        # n=2
        term2 = 2 * term1
        gamma += self.alpha[2] * math.cos(term2) + self.beta[2] * math.sin(term2)
        # n=3
        term3 = 3 * term1
        gamma += self.alpha[3] * math.cos(term3) + self.beta[3] * math.sin(term3)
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
        self._cached_cost = None # Cache for incremental updates

    def add_order(self, order):
        self.orders.append(order)
        self.total_weight += order.weight
        self._cached_cost = None

    def calculate_metrics(self):
        # Return cached if valid
        if self._cached_cost is not None:
            return True, self._cached_cost # Assuming structure hasn't changed since last calc

        if self.total_weight > self.family.max_capacity:
            return False, float('inf')

        current_time = 0.0 
        current_loc = self.depot
        total_manhattan = 0.0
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
                return False, float('inf')
            
            start_service = max(arrival_time, order.window_start)
            current_time = start_service + order.duration
            current_loc = order
            coords.append((order.x, order.y))
            
        # Return to depot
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
            
        total_cost = c_rental + c_fuel + c_radius
        self._cached_cost = total_cost # Update cache
        return True, total_cost

    def is_feasible(self):
        valid, _ = self.calculate_metrics()
        return valid

    def get_costs(self):
        _, cost = self.calculate_metrics()
        return cost
    
    def invalidate_cache(self):
        self._cached_cost = None

# --- LOADERS ---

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
    ranges = [range(8) for _ in families] 
    if len(orders) > 60: ranges = [range(12) for _ in families]
    limit = 6000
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

# --- FAST OPERATORS (IN-PLACE & REVERT) ---

def apply_relocate(solution):
    """Pick random source and dest, move one order. Return (delta_cost, revert_info) or (None, None)."""
    if len(solution) < 2: return None, None
    
    # Pick source
    src_idx = random.randrange(len(solution))
    src_route = solution[src_idx]
    if not src_route.orders: return None, None
    
    # Pick order
    o_idx = random.randrange(len(src_route.orders))
    order = src_route.orders[o_idx]
    
    # Pick dest
    dst_idx = random.randrange(len(solution))
    if src_idx == dst_idx: return None, None
    dst_route = solution[dst_idx]
    
    # Try inserting at random position
    ins_idx = random.randint(0, len(dst_route.orders))
    
    # --- CHECK FEASIBILITY BEFORE COMMIT ---
    # Temporarily modify to check feasibility
    # This is slightly expensive but safer than blindly accepting
    
    # 1. Check Dest Capacity
    if dst_route.total_weight + order.weight > dst_route.family.max_capacity:
        return None, None
    
    # 2. Perform Move
    src_route.orders.pop(o_idx)
    src_route.total_weight -= order.weight
    src_route.invalidate_cache()
    
    dst_route.orders.insert(ins_idx, order)
    dst_route.total_weight += order.weight
    dst_route.invalidate_cache()
    
    # 3. Check Feasibility
    if src_route.is_feasible() and dst_route.is_feasible():
        # Success! Return revert info
        return True, ('relocate', src_route, dst_route, o_idx, ins_idx, order)
    else:
        # Revert immediately
        dst_route.orders.pop(ins_idx)
        dst_route.total_weight -= order.weight
        dst_route.invalidate_cache()
        
        src_route.orders.insert(o_idx, order)
        src_route.total_weight += order.weight
        src_route.invalidate_cache()
        return None, None

def revert_relocate(info):
    _, src_route, dst_route, src_idx, dst_idx, order = info
    # Undo the move: Take from Dest, Put back in Source
    dst_route.orders.pop(dst_idx)
    dst_route.total_weight -= order.weight
    dst_route.invalidate_cache()
    
    src_route.orders.insert(src_idx, order)
    src_route.total_weight += order.weight
    src_route.invalidate_cache()

def apply_swap(solution):
    if len(solution) < 2: return None, None
    
    idxs = random.sample(range(len(solution)), 2)
    r1 = solution[idxs[0]]
    r2 = solution[idxs[1]]
    
    if not r1.orders or not r2.orders: return None, None
    
    i1 = random.randrange(len(r1.orders))
    i2 = random.randrange(len(r2.orders))
    o1 = r1.orders[i1]
    o2 = r2.orders[i2]
    
    # Capacity Check
    if r1.total_weight - o1.weight + o2.weight > r1.family.max_capacity: return None, None
    if r2.total_weight - o2.weight + o1.weight > r2.family.max_capacity: return None, None
    
    # Apply
    r1.orders[i1] = o2
    r1.total_weight += (o2.weight - o1.weight)
    r1.invalidate_cache()
    
    r2.orders[i2] = o1
    r2.total_weight += (o1.weight - o2.weight)
    r2.invalidate_cache()
    
    if r1.is_feasible() and r2.is_feasible():
        return True, ('swap', r1, r2, i1, i2, o1, o2)
    else:
        # Revert
        r1.orders[i1] = o1
        r1.total_weight += (o1.weight - o2.weight)
        r1.invalidate_cache()
        
        r2.orders[i2] = o2
        r2.total_weight += (o2.weight - o1.weight)
        r2.invalidate_cache()
        return None, None

def revert_swap(info):
    _, r1, r2, i1, i2, o1, o2 = info
    # Put o1 back in r1, o2 back in r2
    r1.orders[i1] = o1
    r1.total_weight += (o1.weight - o2.weight)
    r1.invalidate_cache()
    
    r2.orders[i2] = o2
    r2.total_weight += (o2.weight - o1.weight)
    r2.invalidate_cache()

def apply_2opt(solution):
    # Pick random route
    r_idx = random.randrange(len(solution))
    route = solution[r_idx]
    if len(route.orders) < 3: return None, None
    
    i = random.randint(0, len(route.orders)-2)
    j = random.randint(i+1, len(route.orders))
    
    # Apply reversal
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

# --- OPTIMIZATION LOOP ---

def run_optimization(initial_solution, output_file, max_iter, global_best):
    # Initial setup
    curr_sol = initial_solution # We now modify IN PLACE (careful!)
    
    # Calculate initial full cost
    curr_cost = sum(r.get_costs() for r in curr_sol)
    best_cost = curr_cost
    
    # Save if record
    if best_cost < global_best:
        global_best = best_cost
        tosave = [Route(r.family, r.depot) for r in curr_sol]
        for s, d in zip(curr_sol, tosave): d.orders = list(s.orders)
        save_solution(tosave, output_file)

    T = curr_cost * 0.05
    
    for i in range(1, max_iter + 1):
        success = False
        revert_info = None
        
        # Select Move
        rand = random.random()
        if len(curr_sol) > 1 and rand < 0.6:
            if random.random() < 0.5:
                success, revert_info = apply_relocate(curr_sol)
            else:
                success, revert_info = apply_swap(curr_sol)
        else:
            success, revert_info = apply_2opt(curr_sol)
            
        if not success: continue
        
        # Calculate Delta Cost (Only for changed routes)
        # Note: In this simple version we assume 'get_costs()' is fast due to caching
        # Since we modified in place, 'curr_sol' IS the candidate.
        # We just need to check if the new cost is better.
        
        # Recalculate total cost (Optimization: Only sum dirty routes? 
        # For simplicity/safety in Python, just sum all. Caching makes this O(N) not O(N*Orders))
        new_cost = sum(r.get_costs() for r in curr_sol)
        
        delta = new_cost - curr_cost
        
        accepted = False
        if delta < 0:
            accepted = True
        elif random.random() < math.exp(-delta / max(T, 0.001)):
            accepted = True
            
        if accepted:
            curr_cost = new_cost
            if curr_cost < best_cost:
                best_cost = curr_cost
                if best_cost < global_best:
                    global_best = best_cost
                    print(f"    *** NEW RECORD: {global_best:.2f} ***")
                    tosave = [Route(r.family, r.depot) for r in curr_sol]
                    for s, d in zip(curr_sol, tosave): d.orders = list(s.orders)
                    save_solution(tosave, output_file)
        else:
            # REJECT: Revert the move
            if revert_info[0] == 'relocate': revert_relocate(revert_info)
            elif revert_info[0] == 'swap': revert_swap(revert_info)
            elif revert_info[0] == '2opt': revert_2opt(revert_info)
            
        T *= 0.999 # Slow cooling for more iterations
        
    return curr_sol, global_best

def main():
    print("===========================================")
    print("   CALIFRAIS SOLVER V15 (TURBO)   ")
    print("===========================================")
    
    report = []
    
    for idx in INSTANCE_RANGE:
        inst_name = f"instance_{idx:02d}.csv"
        out_name = f"{OUTPUT_PREFIX}_{idx:02d}.csv"
        print(f"\n>>> PROCESSING {inst_name} ...")
        
        families, orders, depot = load_instance_data(inst_name)
        if not families: continue
            
        start_t = time.time()
        best_fleet = solve_best_fleet_mix(families, orders)
        g_best = float('inf')
        
        for run in range(1, NUM_RUNS_PER_INSTANCE + 1):
            use_sort = (run == 1)
            init = generate_feasible_solution(best_fleet, orders, depot, sort_by_window=use_sort)
            if sum(r.get_costs() for r in init) == float('inf'):
                 init = generate_feasible_solution(best_fleet, orders, depot, sort_by_window=False)
            
            # Deep copy init for safety between runs
            run_init = [Route(r.family, r.depot) for r in init]
            for s, d in zip(init, run_init): d.orders = list(s.orders); d.total_weight = s.total_weight
            
            final, g_best = run_optimization(run_init, out_name, MAX_ITERATIONS, g_best)
            print(f"    Run {run}: {sum(r.get_costs() for r in final):.2f}")
            
        elapsed = time.time() - start_t
        report.append((inst_name, g_best, elapsed))
        print(f"    [DONE] Best: {g_best:.2f} | Time: {elapsed:.1f}s")

    print("\nFINAL REPORT:")
    for name, cost, t in report:
        print(f"{name:<15} | {cost:<10.2f} | {t:<6.1f}s")

if __name__ == "__main__":
    main()