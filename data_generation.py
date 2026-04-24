#code for creating the Maps
import time
import numpy as np
import scipy as sp
import math
import matplotlib.pyplot as plt
from collections import OrderedDict as od
from itertools import combinations
import os
from glob import glob
import argparse
from scipy.ndimage import minimum_filter


GRID_RESOLUTION = 1  # 1µm per pixel
DBU_PER_UM = 2000    # Scale factor from netlist


class Node:
	def __init__ (self):
		self.name = '' #stores the netname in entirity
		self.type = [] #type of component like R,V,I
		self.connection = [] #the compponent is connected in between which 2 nodes
		self.value = [] #value of the component
		self.layer = ''
		self.position = []
	def net_display (self):
		print (f'Netname: {self.name}')
		print (f'type: {self.type} && connected between: {self.connection}')
		print (f'value: {self.value} && layers: {self.layer}')
		print (f'location: {self.position}')

def read_spice (netlist_name):
	node_start = ['I','V','R']
	nodes = od()
	components = []
	with open(netlist_name,"r") as Netlist:
		for line in Netlist:
			if line[0][0] not in node_start or not line.strip():
				continue
			values = line.split()
			# print(values)
			comp_type, node1, node2, mag = values[0][0], values[1], values[2],float(values[3])
			# print (comp_type)
			components.append((comp_type, node1, node2, mag))

			for node in (node1,node2):
				if node not in nodes and node != '0':
					val = node.split('_')
					if (len(val) == 4) and  val[2].isdigit() and val[3].isdigit():
						nodes[node] = (int(val[2]),int(val[3]))
				if node == '0' and node not in nodes:
					nodes[node] = [0,0]

	return(nodes,components)

def build_maps(netlist_name):
	GRID_RESOLUTION = 1  # 1µm per pixel
	DBU_PER_UM = 2000    # Scale factor from netlist
	nodes, components = read_spice(netlist_name)


	#grid size check
	valid_coords = [coord for coord in nodes.values() if coord != (None, None)]
	max_x = int(math.ceil(max(x for x,y in valid_coords)/DBU_PER_UM))
	max_y = int(math.ceil(max(y for x,y in valid_coords)/DBU_PER_UM))
	# print(f'max_y:{max_y}')
	# print(f'max_x:{max_x}')
	shape = (max_y + 1,max_x + 1)
	chunk_size = (100,100)
	m4_pitch =28000/DBU_PER_UM


	#initialize the maps

	current_map = np.zeros(shape)
	pdn_density_map = np.zeros(shape)
	distance_map = np.zeros(shape)
	updated_pdn_density_map = np.zeros(shape)

	#voltage source locations

	volt_coords = []

	for comp_type, node1, node2, mag in components:
		# print(comp_type)
		if node1 not in nodes or node2 not in nodes:
			continue
		# if 'm2' in node1 and 'm2' in node1:
			# print(node1)
			# print(node2) 

		x1_dbu, y1_dbu = nodes[node1]
		x2_dbu, y2_dbu = nodes[node2]

		j1, i1 = x1_dbu // DBU_PER_UM, y1_dbu // DBU_PER_UM
		j2, i2 = x2_dbu // DBU_PER_UM, y2_dbu // DBU_PER_UM

		if comp_type == 'I':  # Current source
			# print(mag)
			current_map[j1, i1] += mag
		elif comp_type == 'R':  # Resistor → PDN density
			if mag > 0 :
				w = 1.0/mag
				# print(w)
				if node1.split('_')[1] == 'm4':
					pdn_density_map[j1, i1] += 1
				if node2.split('_')[1] == 'm4':
					pdn_density_map[j2, i2] += 1
		elif comp_type == 'V':  # Voltage source → for distance map
			volt_coords.append((j1, i1))
			# print(f'{i1},{j1}')
			# print(shape)

	
	# normalize to 3 levels for pdn
	m4_to_density = {2:3,3:2,4:1,5:0}
	#max_density = pdn_density_map.max()
	chuncks_x = (max_x+chunk_size[0]-1)//chunk_size[0]
	chuncks_y = (max_y+chunk_size[1]-1)//chunk_size[1]
	chunks = []
	reference = 0
	for i in range(chuncks_x):
		x_chunk_start = i*chunk_size[0]
		x_chunk_end = min((i+1)*(chunk_size[0]),max_x+1)
		for j in range(chuncks_y):
			y_chunk_start = j*chunk_size[1]
			y_chunk_end = min((j+1)*chunk_size[1],max_y+1)

			chunk = pdn_density_map[x_chunk_start:x_chunk_end,y_chunk_start+5:y_chunk_end-3]

			rows_nonzero    = np.any(chunk > 0, axis=1)
			count           = np.count_nonzero(rows_nonzero)
			val = count
			if val not in m4_to_density.keys():
				val = 5
			updated_pdn_density_map[x_chunk_start:x_chunk_end,y_chunk_start:y_chunk_end] = m4_to_density[val]
			if len(chunk)< chunk_size[0]*0.5:
				val = updated_pdn_density_map[x_chunk_start-10,y_chunk_start]
				updated_pdn_density_map[x_chunk_start:x_chunk_end,y_chunk_start:y_chunk_end] = val

	current_map = adaptive_fill_mean(current_map)

	current_map = sp.ndimage.gaussian_filter(current_map,sigma = [0.5,0.5])

	if volt_coords:
		distance_map = compute_inverse_distance(shape,volt_coords)

	return nodes,current_map,pdn_density_map, distance_map, updated_pdn_density_map

def irdeopmap(voltage_file,nodes):
	GRID_RESOLUTION = 1  # 1µm per pixel
	DBU_PER_UM = 2000    # Scale factor from netlist
	valid_coords = [coord for coord in nodes.values() if coord != (None, None)]
	max_x = int(math.ceil(max(x for x,y in valid_coords)/DBU_PER_UM))
	max_y = int(math.ceil(max(y for x,y in valid_coords)/DBU_PER_UM))
	ref_voltage = -np.inf
	shape = (max_y + 1,max_x + 1)
	ir_drop_map = np.zeros(shape)
	with open(voltage_file, "r") as vf:
		volt_lines = [line for line in vf if line.strip() and not line.startswith("Node")]
		ref_voltage = max((float(l.split()[1]) for l in volt_lines if len(l.split()) >= 2), default=1.1)
		for line in volt_lines:
			parts = line.strip().split()
			if len(parts) < 2 or parts[0].split('_')[1] != 'm1':
				continue
			node = parts[0]
			volt = float(parts[1])
			if node in nodes:
				x_dbu, y_dbu = nodes[node]
				i, j = x_dbu // DBU_PER_UM, y_dbu // DBU_PER_UM
				ir_drop_map[i, j] = ref_voltage - volt

	footprint = np.ones((5, 5))
	x_is_zero, y_is_zero = np.where(ir_drop_map == 0)
	local_mean_map = sp.ndimage.generic_filter(ir_drop_map,function=non_zero_mean_filter,footprint=footprint,mode='constant',cval=0.0)
	ir_drop_map[x_is_zero, y_is_zero] = local_mean_map[x_is_zero, y_is_zero]

	return(ir_drop_map)


def non_zero_mean_filter(values):
    non_zero_values = values[values != 0]
    return np.mean(non_zero_values) if non_zero_values.size > 0 else 0


def adaptive_fill_mean(arr, base_window=5, max_window=7):
    arr = np.asarray(arr)
    n_rows, n_cols = arr.shape
#     result = arr.copy()
#     visited = np.zeros_like(arr, dtype=bool)

    if base_window % 2 == 0:
        base_window += 1
    max_window = max(max_window, base_window)
    result = arr.copy()
    filled = result != 0 
    sentinel = result.max() + 1 

    for w in range(base_window, max_window + 1):
    	temp = result.copy()
    	temp[~filled] = sentinel
    	min_filt = minimum_filter(temp, size=w, mode='constant', cval=sentinel)
    	to_fill = ~filled & (min_filt < sentinel)
    	result[to_fill] = min_filt[to_fill]
    	filled[to_fill] = True
    	if filled.all():
            break

    # visited = np.zeros_like(arr, dtype=bool)
#     if max_window is None:
#         max_window = max(n_rows, n_cols)
#     if max_window % 2 == 0:
#         max_window -= 1

#     for i in range(n_rows):
#         for j in range(n_cols):
#             if visited[i, j]:
#                 continue

#             w = base_window
#             region_i2 = min(i + w, n_rows)
#             region_j2 = min(j + w, n_cols)

#             while True:
#                 sub = arr[i:region_i2, j:region_j2]
#                 if sub.size == 0 or np.any(sub):
#                     break
#                 if w < max_window:
#                     w += 1
#                     region_i2 = min(i + w, n_rows)
#                     region_j2 = min(j + w, n_cols)
#                 else:
#                     break

#             sub = arr[i:region_i2, j:region_j2]
#             if sub.size == 0:
#                 continue

#             # compute mean of non-zero values only
#             non_zero_vals = sub[sub > 0]
#             if non_zero_vals.size == 0:
#                 visited[i:region_i2, j:region_j2] = True
#                 continue

#             # mean_val = np.mean(non_zero_vals)
#             fill_val = np.min(non_zero_vals)

#             # fill ONLY the zero locations in the result
#             sub_result = result[i:region_i2, j:region_j2]
#             sub_result[(sub_result == 0)] = fill_val
#             result[i:region_i2, j:region_j2] = sub_result
#             visited[i:region_i2, j:region_j2] = True

    return result



def compute_inverse_distance(shape, volt_coords):
    x, y = shape
    distance_map = np.zeros((x, y))
    volt_array = np.array(volt_coords)
    xi, yi = np.meshgrid(np.arange(x), np.arange(y), indexing='ij')
    xi = xi[:, :, np.newaxis]
    yi = yi[:, :, np.newaxis] 
    vxi = volt_array[:, 0]
    vyi = volt_array[:, 1]
    dx = xi - vxi 
    dy = yi - vyi
    dists = np.sqrt(dx**2 + dy**2)
    inv_sum = np.sum(1.0 / (dists+1e-12), axis=2)  # Sum over all VDDs
    distance_map = 1.0 / inv_sum
    return distance_map



def plot_heatmap(map_data, title="Heatmap", cmap="jet"):
    plt.figure(figsize=(8, 8))
    plt.imshow(map_data, cmap=cmap, origin='lower')
    plt.gca().invert_yaxis()  # flip only the y-axis
    plt.colorbar(label='Value')
    plt.title(title)
    plt.xlabel("X (pixels)")
    plt.ylabel("Y (pixels)")
    plt.tight_layout()
    plt.show()


def plot_all_maps(cm, pdn, dist, ir):
    fig, axs = plt.subplots(2, 2, figsize=(8, 8))
    axs = axs.flatten()

    maps = [
        (cm, "Current Map"),
        (dist, "Effective Distance to VDD"),
        (ir, "IR Drop Map"),
        (pdn, "PDN Density Map (10x10 Coarse Blocks)")
    ]
    cmaps = ['jet', 'jet', 'jet', 'jet', 'jet']

    for idx, (data, title) in enumerate(maps):
        im = axs[idx].imshow(data, cmap=cmaps[idx], origin='lower')
        axs[idx].invert_yaxis()
        axs[idx].set_title(title)
        axs[idx].set_xlabel("X (pixels)")
        axs[idx].set_ylabel("Y (pixels)")
        fig.colorbar(im, ax=axs[idx], fraction=0.046, pad=0.04)

    axs[-1].axis('off')
    plt.tight_layout()
    plt.show()

def save_csv(output_folder, base_name, cm,dist,ir,updn,comma_seperated = True):

	if comma_seperated:
		np.savetxt(os.path.join(output_folder, f"current_map_{base_name}.csv"), cm,delimiter = ",")
		# np.savetxt(os.path.join(output_folder, f"pdn_density_map_{base_name}.csv"), pdn,delimiter = ",")
		np.savetxt(os.path.join(output_folder, f"voltage_source_map_{base_name}.csv"), dist,delimiter = ",")
		np.savetxt(os.path.join(output_folder, f"ir_drop_map_{base_name}.csv"), ir,delimiter = ",")
		np.savetxt(os.path.join(output_folder, f"pdn_density_map_{base_name}.csv"), updn,delimiter = ",")
	else:
		np.save(os.path.join(output_folder, f"current_map_{base_name}.npy"), cm)
		# np.save(os.path.join(output_folder, f"pdn_density_map_{base_name}.npy"))
		np.save(os.path.join(output_folder, f"voltage_source_map_{base_name}.npy"), dist)
		np.save(os.path.join(output_folder, f"ir_drop_map_{base_name}.npy"), ir)
		np.save(os.path.join(output_folder, f"pdn_density_map_{base_name}.npy"),updn)

def search_files(sp_folder, voltage_folder, output_folder,comma_seperated = True):

	os.makedirs(output_folder, exist_ok=True)
	if not(os.path.exists(sp_folder)) and not(os.path.exists(voltage_folder)):
		print(f"The input files may not exist")
		exit(1)
	sp_files = glob(os.path.join(sp_folder, "*.sp"))
	for sp_path in sp_files:
		base_name = os.path.splitext(os.path.basename(sp_path))[0]
		voltage_path = os.path.join(voltage_folder, f"{base_name}.voltage")
		if not os.path.exists(voltage_path):
			print(f"Voltage file not found for {base_name}, skipping...")
			continue
		print(f"Processing: {base_name}")


		try:
			print(f"trying to build the maps for {base_name}")
			start_time = time.time()
			nodes,cm,pdn, dist, updn = build_maps(sp_path)
			ir = irdeopmap(voltage_path,nodes)

		except Exception as e:
			print(f"❗ Error processing {base_name}: {e}")
			continue
		print(f"🤖 processing done in {(time.time() - start_time)} seconds \n now saving data")
		save_csv(output_folder, base_name, cm, dist, ir, updn,comma_seperated)

if __name__ == "__main__":

	parser = argparse.ArgumentParser(description="Batch-process SPICE .sp files and corresponding .voltage files to generate current, PDN, distance and IR-drop maps.")
	parser.add_argument("-spice_netlist",      required=True, help="Path to folder containing .sp netlists")
	parser.add_argument("-voltage_file", required=True, help="Path to folder containing .voltage files")
	parser.add_argument("-output",  required=True, help="Where to save the .npy maps and .png plots")
	parser.add_argument("-save_image",required=False,action = 'store_true', help="to save the csv files as images")
	try:
		args = parser.parse_args()
	except Exception as e:
		print(f"i believe you have not given some arguments or have given them wrong({e})")
		exit(1)
	
	sp_folder      = args.spice_netlist
	voltage_folder = args.voltage_file
	output_folder  = args.output

	overall_start_time = time.time()

	search_files(sp_folder, voltage_folder, output_folder)

	print("✅ All batches processed and saved.\n")
	print(f"\033[31m***************Total runtime = {(time.time()-overall_start_time)}***************\033[0m \n")