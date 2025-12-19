import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata



def plot_dogbone_results():
    # Load the CSV file
    file_path = "D:/TU_Braunschweig_files/AFEM/AFEM_Code/postprocessing/unknowns_at_nodes.csv"  
    df = pd.read_csv(file_path)

    # Filter the rows where 'x' is greater than or equal to 0.015
    filtered_df = df[df['x'] >= 0.015]

    # Calculate min and max for both x and y in the filtered DataFrame
    min_x = filtered_df['x'].min()
    max_x = filtered_df['x'].max()

    min_y = filtered_df['y'].min()
    max_y = filtered_df['y'].max()

    # Print the results
    print(f"Filtered data statistics:")
    print(f"Min x: {min_x}, Max x: {max_x}")
    print(f"Min y: {min_y}, Max y: {max_y}")

    # Save the filtered data back to a new CSV file
    output_file = "D:/TU_Braunschweig_files/AFEM/AFEM_Code/postprocessing/unknowns_at_nodes_filtered.csv"
    filtered_df.to_csv(output_file, index=False)

    print(f"Filtered data saved to {output_file}")

    # Load the displacement data
    data = pd.read_csv("D:/TU_Braunschweig_files/AFEM/AFEM_Code/postprocessing/unknowns_at_nodes_filtered.csv")

    # Extract necessary columns from data
    x_filtered = data['x']
    y_filtered = data['y']
    u_x_filtered = data['u']
    u_y_filtered = data['v']


    # Step 2: Define the Geometry and Mask
    rect_min_x = 0.015
    rect_max_x = 0.1
    rect_min_y = 0.005
    rect_max_y = 0.025
    hole_center = (0.06, 0.015)
    hole_radius = 0.004

    # Create a grid of points over the rectangular area
    grid_x, grid_y = np.meshgrid(
        np.linspace(rect_min_x, rect_max_x, 500),
        np.linspace(rect_min_y, rect_max_y, 300)
    )

    mask = (np.sqrt((grid_x - hole_center[0])**2 + (grid_y - hole_center[1])**2) >= hole_radius)
    # Step 3: Perform Linear Interpolation on Filtered Data
    u_x_grid = griddata((x_filtered, y_filtered), u_x_filtered, (grid_x, grid_y), method='linear')
    u_y_grid = griddata((x_filtered, y_filtered), u_y_filtered, (grid_x, grid_y), method='linear')


    # Apply the mask to create a "hole" in the grid
    u_x_grid[~mask] = np.nan
    u_y_grid[~mask] = np.nan
    # Step 4: Plot the Interpolated Displacement Fields

    # Plot the interpolated displacement in the x-direction
    plt.figure(figsize=(10, 8))

    plt.subplot(2, 1, 1)
    plt.pcolormesh(grid_x, grid_y, u_x_grid, shading='auto', cmap='jet')
    plt.colorbar(label='x-displacement [m]')
    plt.xlabel('x [m]', fontsize=14)
    plt.ylabel('y [m]', fontsize=14)
    plt.title('Displacements in x-dimension', fontsize=16)
    plt.title('Displacements in x-dimension',fontsize =16)

    # Plot the interpolated displacement in the y-direction with limited color scale
    plt.subplot(2, 1, 2)
    plt.pcolormesh(grid_x, grid_y, u_y_grid, shading='auto', cmap='jet')
    plt.colorbar(label='y-displacement [m]')
    plt.xlabel('x [m]')
    plt.ylabel('y [m]')
    plt.title('Displacements in y-dimension')

    plt.tight_layout()
    plt.show()
