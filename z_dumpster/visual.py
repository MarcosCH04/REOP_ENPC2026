import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_solution(instance_path, solution_path, output_image):
    # 1. Load Data
    inst_df = pd.read_csv(instance_path)
    sol_df = pd.read_csv(solution_path)
    
    # 2. Coordinate Transformation (Lat/Lon to Meters from Depot)
    RHO = 6.371e6
    to_rad = np.pi / 180
    depot = inst_df[inst_df['id'] == 0].iloc[0]
    phi_0, lam_0 = depot['latitude'], depot['longitude']
    
    inst_df['y'] = RHO * to_rad * (inst_df['latitude'] - phi_0)
    inst_df['x'] = RHO * np.cos(phi_0 * to_rad) * to_rad * (inst_df['longitude'] - lam_0)
    coords = {int(r['id']): (r['x'], r['y']) for _, r in inst_df.iterrows()}
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot Depot & Customers
    ax.scatter(0, 0, c='red', marker='s', s=200, label='Depot (Rungis)', zorder=5)
    all_cust_x = [v[0] for k, v in coords.items() if k != 0]
    all_cust_y = [v[1] for k, v in coords.items() if k != 0]
    ax.scatter(all_cust_x, all_cust_y, c='lightgray', s=30, zorder=1)

    # 3. Define Line Styles by Family
    # Family 1 = Solid, Family 2 = Dashed, Family 3 = Dash-Dot
    style_map = {1: '-', 2: '--', 3: '-.'}
    
    colors = plt.cm.get_cmap('tab20', len(sol_df))
    
    for i, row in sol_df.iterrows():
        fam_id = int(row['family'])
        order_ids = [int(val) for val in row[1:] if pd.notnull(val) and str(val).strip() != '']
        
        if not order_ids: continue
            
        path_x = [0] + [coords[oid][0] for oid in order_ids] + [0]
        path_y = [0] + [coords[oid][1] for oid in order_ids] + [0]
        
        # Apply the line style based on family
        l_style = style_map.get(fam_id, '-')
        route_label = f"Route {i+1} (Family {fam_id})"
        
        ax.plot(path_x, path_y, marker='o', markersize=4, linewidth=2, 
                linestyle=l_style, color=colors(i), label=route_label, alpha=0.8)
        
        for oid in order_ids:
            ax.annotate(str(oid), (coords[oid][0], coords[oid][1]), 
                        textcoords="offset points", xytext=(0,5), ha='center', fontsize=8)

    # 4. Final Formatting
    ax.set_title(f"Route Visualization: {os.path.basename(solution_path)}")
    ax.set_xlabel("Meters East from Depot")
    ax.set_ylabel("Meters North from Depot")
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Place legend and add a custom entry for line styles
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
    
    # Adding a visual guide for the line types
    ax.text(1.05, 0.4, "Line Styles:\nSolid: Family 1\nDashed: Family 2\nDash-Dot: Family 3", 
            transform=ax.transAxes, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_image)
    print(f"Visualization saved to {output_image}")

if __name__ == "__main__":
    # You can now run this for instance 01
    plot_solution('instance_05.csv', 'solutions/solution_05.csv', 'route_map_05.png')