import pandas as pd
import numpy as np
import math
import random
import time
import sys
import os
import copy

# --- CONFIGURATION ---
OUTPUT_PREFIX = "solution_v46"
VEHICLES_FILE = 'vehicles.csv'

# STRATEGY TABLE
# We lock the fleets that we have mathematically verified are capable.
STRATEGIES = [
    # INSTANCE 5: N=6
    # Fleet: [3, 3, 2, 1, 1, 1] (Rent 1990). Cap: 9000 > 8532.
    # We rely on K-Means to fix the "Delay" issue by clustering.
    (5, 6, [3, 3, 2, 1, 1, 1], 600),
    
    # INSTANCE 6: N=8
    # Fleet: [3, 3, 2, 2, 1, 1, 1, 1] (Rent ~2600).
    (6, 8, [3, 3, 2, 2, 1, 1, 1, 1], 900),
    
    # INSTANCE 7: N=12
    # Fleet: 3 Big, 3 Medium, 6 Small
    (7, 12, [3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1], 900),
    
    # INSTANCE 8: N=15
    # Fleet: 4 Big, 4 Medium, 7 Small
    (8, 15, [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1], 900),
    
    # INSTANCE 9: N=20
    (9, 20, [3]*6 + [2]*6 + [1]*8, 1200),
    
    # INSTANCE 10: N=27
    (10, 27, [3]*8 + [2]*8 + [1]*11, 1200),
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
        
        # 1. Capacity (Nuclear)
        cap_diff = max(0.0, self.total_weight - self.family.max_capacity)
        c_cap = cap_diff * 10000000.0 

        # 2. Time Window
        possible_starts = [0, 900, 1800, 2700, 3600] 
        best_delay = float('inf')
        
        dists = []
        curr = self.depot
        coords = []
        for o in self.orders:
            d = abs(curr.x - o.x) + abs(curr.y - o.y)
            dists.append(d)
            coords.append((o.x, o.y))
            curr = o
        dists.append(abs(curr.x - self.depot.x) + abs(curr.y - self.depot.y))
        total_dist_manhattan = sum(dists)
        
        for st in possible_starts:
            curr_t = st
            delay_sum = 0.0
            for i, order in enumerate(self.orders):
                dist = dists[i]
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
            
            if delay_sum < best_delay: best_delay = delay_sum
            if best_delay == 0: break
            
        c_rent = self.family.rental_cost
        c_fuel = self.family.fuel_cost * total_dist_manhattan
        
        c_rad = 0.0
        if len(self.orders) > 1:
            max_d2 = 0.0
            for i in range(len(coords)):
                for j in range(i+1, len(coords)):
                    dx = coords[i][0]-coords[j][0]
                    dy = coords[i][1]-coords[j][1]
                    d2 = dx*dx + dy*dy
                    if d2 > max_d2: max_d2 = d2
            c_rad = self.family.radius_cost * (0.5 * math.sqrt(max_d2))
            
        base_cost = c_rent + c_fuel + c_rad
        self._cached_metrics = (base_cost, best_delay, c_cap)
        return (base_cost, best_delay, c_cap)

    def invalidate_cache(self):
        self._cached_metrics = None

# --- LOADERS ---
def load_data(inst_id):
    fname = f"instance_{inst_id:02d}.csv"
    if not os.path.exists(fname): return None, None, None
    v = pd.read_csv(VEHICLES_FILE)
    fams = [VehicleFamily(r) for _, r in v.iterrows()]
    i_df = pd.read_csv(fname)
    d_row = i_df.iloc[0]
    d_lat = d_row['latitude']
    depot = Order(d_row, d_lat)
    depot.x = RHO * math.cos(math.radians(d_lat)) * math.radians(depot.lon)
    depot.y = RHO * math.radians(d_lat)
    orders = [Order(r, d_lat) for _, r in i_df.iloc[1:].iterrows()]
    return fams, orders, depot

# --- K-MEANS INITIALIZATION (THE SECRET WEAPON) ---
def init_kmeans(fleet, orders, depot):
    K = len(fleet)
    if K == 0: return []
    
    # 1. Random Centroids
    centroids = random.sample([(o.x, o.y) for o in orders], K)
    
    clusters = [[] for _ in range(K)]
    
    # 2. Iterate K-Means
    for _ in range(10):
        clusters = [[] for _ in range(K)]
        for o in orders:
            # Find nearest centroid
            best_k = 0
            min_dist = float('inf')
            for k, (cx, cy) in enumerate(centroids):
                d = (o.x - cx)**2 + (o.y - cy)**2
                if d < min_dist:
                    min_dist = d
                    best_k = k
            clusters[best_k].append(o)
            
        # Update centroids
        for k in range(K):
            if clusters[k]:
                avg_x = sum(o.x for o in clusters[k]) / len(clusters[k])
                avg_y = sum(o.y for o in clusters[k]) / len(clusters[k])
                centroids[k] = (avg_x, avg_y)
    
    # 3. Match Clusters to Trucks
    # Sort clusters by Weight (Heaviest first)
    cluster_weights = []
    for k in range(K):
        w = sum(o.weight for o in clusters[k])
        cluster_weights.append((w, clusters[k]))
    cluster_weights.sort(key=lambda x: x[0], reverse=True)
    
    # Sort fleet by Capacity (Biggest first)
    # We must copy fleet list to not mess up original
    sorted_fleet = sorted(fleet, key=lambda f: f.max_capacity, reverse=True)
    
    routes = []
    for i in range(K):
        truck = sorted_fleet[i]
        cluster_w, cluster_orders = cluster_weights[i]
        
        r = Route(truck, depot)
        
        # Optimize order within cluster (TSP-ish nearest neighbor)
        curr = depot
        unvisited = list(cluster_orders)
        while unvisited:
            # Find nearest
            best_idx = 0
            min_d = float('inf')
            for j, u in enumerate(unvisited):
                d = abs(curr.x - u.x) + abs(curr.y - u.y)
                if d < min_d:
                    min_d = d
                    best_idx = j
            
            next_o = unvisited.pop(best_idx)
            r.orders.append(next_o)
            r.total_weight += next_o.weight
            curr = next_o
            
        routes.append(r)
        
    return routes

# --- SOLVER ENGINE ---
def get_score(sol, delay_pen):
    c_base = 0.0
    c_delay = 0.0
    c_cap = 0.0
    for r in sol:
        if not r.orders: continue
        b, d, c = r.calculate_metrics()
        c_base += b
        c_delay += d
        c_cap += c
    return c_base + (c_delay * delay_pen) + c_cap, c_base, c_delay, c_cap

def apply_move(solution, op_type):
    active_idxs = [i for i, r in enumerate(solution) if r.orders]
    if not active_idxs: return False, None
    r1_idx = random.choice(active_idxs)
    r1 = solution[r1_idx]
    
    if op_type == '2opt':
        if len(r1.orders) < 3: return False, None
        i = random.randint(0, len(r1.orders)-2)
        j = random.randint(i+1, len(r1.orders))
        backup = list(r1.orders)
        r1.orders[i:j] = reversed(r1.orders[i:j])
        r1.invalidate_cache()
        return True, ('2opt', r1, backup)
    elif op_type == 'relocate':
        r2_idx = random.randint(0, len(solution)-1)
        r2 = solution[r2_idx]
        if not r1.orders: return False, None
        o_idx = random.randrange(len(r1.orders))
        o = r1.orders[o_idx]
        r1.orders.pop(o_idx); r1.total_weight -= o.weight; r1.invalidate_cache()
        ins_idx = random.randint(0, len(r2.orders))
        r2.orders.insert(ins_idx, o); r2.total_weight += o.weight; r2.invalidate_cache()
        return True, ('relocate', r1, r2, o_idx, ins_idx, o)
    elif op_type == 'swap':
        r2_idx = random.choice(active_idxs)
        r2 = solution[r2_idx]
        if not r1.orders or not r2.orders: return False, None
        i1 = random.randrange(len(r1.orders))
        i2 = random.randrange(len(r2.orders))
        o1, o2 = r1.orders[i1], r2.orders[i2]
        r1.orders[i1] = o2; r1.total_weight += (o2.weight - o1.weight)
        r2.orders[i2] = o1; r2.total_weight += (o2.weight - o1.weight)
        r1.invalidate_cache(); r2.invalidate_cache()
        return True, ('swap', r1, r2, i1, i2, o1, o2)
    return False, None

def revert_move(info):
    op = info[0]
    if op == '2opt':
        r1, backup = info[1], info[2]
        r1.orders = backup; r1.invalidate_cache()
    elif op == 'relocate':
        r1, r2, si, di, o = info[1:]
        r2.orders.pop(di); r2.total_weight -= o.weight; r2.invalidate_cache()
        r1.orders.insert(si, o); r1.total_weight += o.weight; r1.invalidate_cache()
    elif op == 'swap':
        r1, r2, i1, i2, o1, o2 = info[1:]
        r1.orders[i1] = o1; r1.total_weight += (o1.weight - o2.weight)
        r2.orders[i2] = o2; r2.total_weight += (o2.weight - o1.weight)
        r1.invalidate_cache(); r2.invalidate_cache()

def destroy_repair(sol, depot):
    # Standard LNS
    active = [r for r in sol if r.orders]
    if not active: return
    all_o = []
    for r in active:
        for o in r.orders: all_o.append((r,o))
    
    n_rem = int(len(all_o) * 0.30)
    if n_rem < 2: return
    
    removed = []
    targets = random.sample(all_o, n_rem)
    for r, o in targets:
        r.orders.remove(o); r.total_weight -= o.weight; r.invalidate_cache()
        removed.append(o)
    
    random.shuffle(removed)
    for o in removed:
        best_cost = float('inf'); best_r = -1; best_p = -1
        for r_idx, r in enumerate(sol):
            # Try start, end, and 2 random
            pos_cands = [0, len(r.orders)]
            if len(r.orders) > 2:
                pos_cands.extend(random.sample(range(1, len(r.orders)), 2))
            
            for p in set(pos_cands):
                if p > len(r.orders): p = len(r.orders)
                
                prev = r.orders[p-1] if p>0 else depot
                curr = r.orders[p] if p<len(r.orders) else depot
                cost = (abs(prev.x-o.x)+abs(prev.y-o.y)) + (abs(o.x-curr.x)+abs(o.y-curr.y)) - (abs(prev.x-curr.x)+abs(prev.y-curr.y))
                if r.total_weight + o.weight > r.family.max_capacity: cost += 1e7
                if cost < best_cost: best_cost = cost; best_r = r_idx; best_p = p
        
        if best_r != -1:
            sol[best_r].orders.insert(best_p, o); sol[best_r].total_weight += o.weight; sol[best_r].invalidate_cache()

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
    print("=== CALIFRAIS v46 (The Chainsaw) ===")
    
    for inst_id, target_n, fleet_ids, limit_time in STRATEGIES:
        print(f"\n>>> TARGET: Instance {inst_id} | Force N={target_n} | Time={limit_time}s")
        
        fams, orders, depot = load_data(inst_id)
        if not fams: continue
        
        # Reconstruct fleet objects
        fleet = []
        for fid in fleet_ids:
            f_obj = next(f for f in fams if f.id == fid)
            fleet.append(f_obj)
            
        print(f"   Fleet: {fleet_ids} | Rent: {sum(f.rental_cost for f in fleet):.0f}")
        
        # 1. K-Means (The Magic)
        print("   Running K-Means Clustering...")
        curr_sol = init_kmeans(fleet, orders, depot)
        
        best_g_cost = float('inf')
        
        delay_pen = 50.0 
        curr_s, c_b, c_d, c_c = get_score(curr_sol, delay_pen)
        
        # Save Init if valid
        if c_d == 0 and c_c == 0:
            if c_b < best_g_cost:
                best_g_cost = c_b
                save_sol(curr_sol, f"{OUTPUT_PREFIX}_{inst_id:02d}.csv")
                print(f"   [INIT] VALID K-MEANS: {c_b:.2f}")
        else:
            print(f"   [INIT] Invalid (Delay {c_d:.0f}, Cap {c_c/1e7:.0f}kg)")
            
        temp = curr_s * 0.05
        start_time = time.time()
        end_time = start_time + limit_time
        it = 0
        
        while time.time() < end_time:
            it += 1
            
            if it % 500 == 0:
                if c_d > 0 or c_c > 0: delay_pen *= 1.2
                else: delay_pen = max(10.0, delay_pen * 0.95)
                curr_s, _, _, _ = get_score(curr_sol, delay_pen)
            
            # Operator Selection
            if c_d == 0 and c_c == 0:
                if random.random() < 0.9: op = random.choice(['2opt', 'swap', 'relocate'])
                else: op = 'lns'
            else:
                if random.random() < 0.4: op = 'lns'
                else: op = random.choice(['swap', 'relocate'])
                
            backup = None
            if op == 'lns':
                backup = [copy.deepcopy(r) for r in curr_sol]
                destroy_repair(curr_sol, depot)
                suc = True
            else:
                suc, info = apply_move(curr_sol, op)
                
            if not suc: continue
            
            new_s, n_b, n_d, n_c = get_score(curr_sol, delay_pen)
            delta = new_s - curr_s
            
            if delta < 0 or random.random() < math.exp(-delta / max(temp, 1e-5)):
                curr_s = new_s
                c_d, c_c = n_d, n_c
                if n_d == 0 and n_c == 0:
                    if n_b < best_g_cost:
                        best_g_cost = n_b
                        save_sol(curr_sol, f"{OUTPUT_PREFIX}_{inst_id:02d}.csv")
                        print(f"      [Iter {it}] NEW RECORD: {n_b:.2f}")
            else:
                if op == 'lns': curr_sol = backup
                else: revert_move(info)
                
            temp *= 0.9998
            
            if it % 2000 == 0:
                print(f"      Iter {it} | Best: {best_g_cost if best_g_cost < 1e9 else 'None'} | Delay: {c_d:.0f}", end='\r')

    print("\nDone.")

if __name__ == "__main__":
    main()