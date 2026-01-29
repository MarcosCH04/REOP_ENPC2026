import pandas as pd
import numpy as np
import math
import random
import time
import sys
import os
import itertools
import copy

# --- CONFIGURATION ---
VEHICLES_FILE = 'vehicles.csv'
OUTPUT_PREFIX = "solution"
MAX_ITERATIONS = 200000  # Extreme effort for hard targets

# TARGETS FROM YOUR TABLE
# (Instance ID, List of Family IDs)
TARGETS = [
    # Instance 3: Table says [2, 3] (800€). Current Best ~1340.
    (3, [2, 3]),
    
    # Instance 4: Table says [2, 3, 3] (1210€). Current Best ~1860.
    (4, [2, 3, 3]),
    
    # Instance 5: Table says [1, 3, 3, 3] (1490€). Current Best ~2474.
    (5, [1, 3, 3, 3]),
    
    # Instance 6: Table says [1, 3, 3, 3, 3] (1900€). Current Best ~3260.
    (6, [1, 3, 3, 3, 3])
]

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
        
        # 1. Capacity Penalty (Hard constraint logic, soft penalty)
        cap_pen = 0.0
        if self.total_weight > self.family.max_capacity:
            cap_pen = (self.total_weight - self.family.max_capacity) * 100000.0

        # 2. Smooth Time Warp
        # Check multiple starts, pick BEST (lowest delay)
        possible_starts = [0, 900, 1800, 2700, 3600, 5400]
        best_delay = float('inf')
        
        # Pre-calc geometry
        dists = []
        curr = self.depot
        for o in self.orders:
            d = abs(curr.x - o.x) + abs(curr.y - o.y)
            dists.append(d)
            curr = o
        dists.append(abs(curr.x - self.depot.x) + abs(curr.y - self.depot.y))
        total_dist_manhattan = sum(dists)
        
        for st in possible_starts:
            curr_t = st
            delay_sum = 0.0
            
            for i, order in enumerate(self.orders):
                dist = dists[i]
                # Physics
                ref = (dist / self.family.speed) + self.family.parking_time
                gamma = self.family.get_traffic_factor(curr_t)
                travel = ref * gamma
                
                arr = curr_t + travel
                if arr > order.window_end:
                    delay_sum += (arr - order.window_end)
                    start_s = arr
                else:
                    start_s = max(arr, order.window_start)
                curr_t = start_s + order.duration
            
            if delay_sum < best_delay:
                best_delay = delay_sum
            if best_delay == 0: break
            
        c_rent = self.family.rental_cost
        c_fuel = self.family.fuel_cost * total_dist_manhattan
        
        # Radius (approx)
        c_rad = 0.0
        if len(self.orders) > 1:
            # Quick bounding box approx for speed? Or stick to Euclidean diam?
            # Stick to Euclidean diam for accuracy
            coords = [(o.x, o.y) for o in self.orders]
            max_d = 0.0
            for i in range(len(coords)):
                for j in range(i+1, len(coords)):
                    dx = coords[i][0]-coords[j][0]
                    dy = coords[i][1]-coords[j][1]
                    d2 = dx*dx + dy*dy
                    if d2 > max_d: max_d = d2
            c_rad = self.family.radius_cost * (0.5 * math.sqrt(max_d))
            
        base_cost = c_rent + c_fuel + c_rad
        self._cached_metrics = (base_cost, best_delay, cap_pen)
        return (base_cost, best_delay, cap_pen)

    def invalidate_cache(self):
        self._cached_metrics = None

# --- LOADERS ---
def load_data(inst_id):
    fname = f"instance_{inst_id:02d}.csv"
    if not os.path.exists(fname): return None, None, None
    v = pd.read_csv(VEHICLES_FILE)
    fams = [VehicleFamily(r) for _, r in v.iterrows()]
    fam_map = {f.id: f for f in fams}
    
    i_df = pd.read_csv(fname)
    d_row = i_df.iloc[0]
    d_lat = d_row['latitude']
    depot = Order(d_row, d_lat)
    depot.x = RHO * math.cos(math.radians(d_lat)) * math.radians(depot.lon)
    depot.y = RHO * math.radians(d_lat)
    orders = [Order(r, d_lat) for _, r in i_df.iloc[1:].iterrows()]
    return fam_map, orders, depot

def generate_random_sol(fleet, orders, depot):
    routes = [Route(f, depot) for f in fleet]
    # Simple Random Distribution
    shuffled = list(orders)
    random.shuffle(shuffled)
    for o in shuffled:
        # Try fit cap
        placed = False
        for r in routes:
            if r.total_weight + o.weight <= r.family.max_capacity:
                r.orders.append(o)
                r.total_weight += o.weight
                placed = True
                break
        if not placed:
            # Force random
            r = random.choice(routes)
            r.orders.append(o)
            r.total_weight += o.weight
    return routes

def get_cost(sol, pen):
    c_base = 0.0
    c_delay = 0.0
    c_cap = 0.0
    for r in sol:
        if not r.orders: continue
        b, d, c = r.calculate_metrics()
        c_base += b
        c_delay += d
        c_cap += c
    return c_base + (c_delay * pen) + c_cap, c_base, c_delay, c_cap

def apply_op(sol):
    active = [r for r in sol if r.orders]
    if not active: return False, None
    r1 = random.choice(active)
    
    op = random.choice(['relocate', 'swap', '2opt', 'or_opt'])
    
    if op == '2opt':
        if len(r1.orders)<3: return False, None
        i, j = sorted(random.sample(range(len(r1.orders)+1), 2))
        if i==j or abs(i-j)<2: return False, None
        bak = list(r1.orders)
        r1.orders[i:j] = reversed(r1.orders[i:j])
        r1.invalidate_cache()
        return True, ('2opt', r1, bak)
        
    elif op == 'relocate':
        r2 = sol[random.randint(0, len(sol)-1)]
        oidx = random.randrange(len(r1.orders))
        o = r1.orders[oidx]
        # Skip capacity check to allow tunneling through infeasible space
        r1.orders.pop(oidx); r1.total_weight -= o.weight; r1.invalidate_cache()
        iidx = random.randint(0, len(r2.orders))
        r2.orders.insert(iidx, o); r2.total_weight += o.weight; r2.invalidate_cache()
        return True, ('relocate', r1, r2, oidx, iidx, o)
        
    elif op == 'swap':
        r2 = random.choice(active)
        i1, i2 = random.randrange(len(r1.orders)), random.randrange(len(r2.orders))
        o1, o2 = r1.orders[i1], r2.orders[i2]
        r1.orders[i1]=o2; r1.total_weight += (o2.weight-o1.weight); r1.invalidate_cache()
        r2.orders[i2]=o1; r2.total_weight += (o1.weight-o2.weight); r2.invalidate_cache()
        return True, ('swap', r1, r2, i1, i2, o1, o2)
        
    elif op == 'or_opt':
        if len(r1.orders)<4: return False, None
        slen = random.choice([2,3])
        si = random.randint(0, len(r1.orders)-slen)
        seg = r1.orders[si:si+slen]
        w = sum(o.weight for o in seg)
        del r1.orders[si:si+slen]; r1.total_weight -= w; r1.invalidate_cache()
        r2 = sol[random.randint(0, len(sol)-1)]
        ii = random.randint(0, len(r2.orders))
        r2.orders[ii:ii] = seg; r2.total_weight += w; r2.invalidate_cache()
        return True, ('or_opt', r1, r2, si, ii, seg, w)
        
    return False, None

def revert(info):
    op = info[0]
    if op == '2opt':
        info[1].orders = info[2]; info[1].invalidate_cache()
    elif op == 'relocate':
        r1, r2, si, di, o = info[1:]
        r2.orders.pop(di); r2.total_weight -= o.weight; r2.invalidate_cache()
        r1.orders.insert(si, o); r1.total_weight += o.weight; r1.invalidate_cache()
    elif op == 'swap':
        r1, r2, i1, i2, o1, o2 = info[1:]
        r1.orders[i1]=o1; r1.total_weight += (o1.weight-o2.weight); r1.invalidate_cache()
        r2.orders[i2]=o2; r2.total_weight += (o2.weight-o1.weight); r2.invalidate_cache()
    elif op == 'or_opt':
        r1, r2, si, di, seg, w = info[1:]
        del r2.orders[di:di+len(seg)]; r2.total_weight -= w; r2.invalidate_cache()
        r1.orders[si:si] = seg; r1.total_weight += w; r1.invalidate_cache()

def save_sol(sol, fname):
    active = [r for r in sol if r.orders]
    maxlen = max(len(r.orders) for r in active) if active else 0
    head = ['family'] + [f'order_{i+1}' for i in range(maxlen)]
    with open(fname, 'w') as f:
        f.write(','.join(head)+'\n')
        for r in active:
            line = [str(r.family.id)] + [str(o.id) for o in r.orders] + ['']*(maxlen-len(r.orders))
            f.write(','.join(line)+'\n')

def main():
    print("=== CALIFRAIS V32 (NUTCRACKER) ===")
    
    for inst_id, target_ids in TARGETS:
        fname = f"instance_{inst_id:02d}.csv"
        outname = f"{OUTPUT_PREFIX}_{inst_id:02d}.csv"
        print(f"\n>>> TARGETING {fname} with Fleet {target_ids}...")
        
        fam_map, orders, depot = load_data(inst_id)
        if not fam_map: continue
        
        fleet = [fam_map[fid] for fid in target_ids]
        
        best_g_cost = float('inf')
        
        # Multiple Attempts (Restarts)
        for attempt in range(1, 21): # 20 attempts
            # print(f"  Attempt {attempt}...")
            curr = generate_random_sol(fleet, orders, depot)
            
            pen = 0.5
            cost, base, delay, cap = get_cost(curr, pen)
            
            if delay == 0 and cap == 0:
                if base < best_g_cost:
                    best_g_cost = base
                    save_sol(curr, outname)
            
            T = cost * 0.05
            
            for i in range(MAX_ITERATIONS):
                if i % 2000 == 0:
                    if delay > 0 or cap > 0: pen *= 1.4
                    else: pen = max(0.5, pen * 0.9)
                    cost, _, _, _ = get_cost(curr, pen)
                    
                suc, info = apply_op(curr)
                if not suc: continue
                
                n_cost, n_base, n_del, n_cap = get_cost(curr, pen)
                delta = n_cost - cost
                
                if delta < 0 or random.random() < math.exp(-delta/max(T, 0.001)):
                    cost, base, delay, cap = n_cost, n_base, n_del, n_cap
                    if delay == 0 and cap == 0:
                        if base < best_g_cost:
                            best_g_cost = base
                            print(f"    *** CRACKED! {best_g_cost:.2f} (Attempt {attempt}, Iter {i}) ***")
                            save_sol(curr, outname)
                else:
                    revert(info)
                    
                T *= 0.9998
                
            if best_g_cost != float('inf'):
                # If we found at least one valid solution in this attempt, keep it.
                # Just move to next attempt to see if we find a better one.
                pass
                
        if best_g_cost == float('inf'):
            print("    -> Failed to crack this target.")
        else:
            print(f"    -> SUCCESS. Final Best: {best_g_cost:.2f}")

if __name__ == "__main__":
    main()