import numpy as np
import random
import matplotlib.pyplot as plt
from geopy.geocoders import Nominatim
from time import sleep

# -----------------------------
# CONFIGURATION PARAMETERS
# -----------------------------
PHEROMONE_IMPORTANCE = 1.0    # alpha
DISTANCE_IMPORTANCE = 2.0     # beta
EVAPORATION_RATE = 0.8        # rho
PHEROMONE_CONSTANT = 100      # Q
NUM_ANTS = 20
MAX_ITERATIONS = 100
INITIAL_PHEROMONE = 0.01

# -----------------------------
# UTILITY FUNCTIONS
# -----------------------------
def euclidean_distance(a, b):
    """Compute Euclidean distance between two coordinates."""
    if np.array_equal(a, b):
        return 0.0
    return np.hypot(a[0] - b[0], a[1] - b[1])

def total_path_length(points, path):
    """Compute total length of a given tour."""
    return sum(
        euclidean_distance(points[path[i]], points[path[(i + 1) % len(points)]])
        for i in range(len(path))
    )

def load_city_coordinates(city_names_file):
    """Read city names from a file and convert them into coordinates using geopy."""
    geolocator = Nominatim(user_agent="IND_TSP_GEO")
    names, coords = [], []

    with open(city_names_file, "r") as file:
        for city in file:
            city = city.strip()
            if not city:
                continue

            try:
                location = geolocator.geocode(f"{city}, India", timeout=10)
                if location:
                    names.append(city)
                    coords.append([round(location.longitude, 2), round(location.latitude, 2)])
                    print(f"Loaded: {city} → ({coords[-1][0]}, {coords[-1][1]})")
                    sleep(1)  # avoid hitting API rate limits
            except Exception as e:
                print(f"Skipping {city} due to error: {e}")

    return np.array(coords), names

# -----------------------------
# ANT COLONY LOGIC
# -----------------------------
def select_next_city(pheromone, distance_matrix, visited, current_city):
    """Select next city based on pheromone trails and distance heuristics."""
    num_cities = len(distance_matrix)
    probabilities = np.zeros(num_cities)

    for j in range(num_cities):
        if j not in visited:
            tau = pheromone[current_city][j] ** PHEROMONE_IMPORTANCE
            eta = (1.0 / distance_matrix[current_city][j]) ** DISTANCE_IMPORTANCE
            probabilities[j] = tau * eta

    probabilities /= np.sum(probabilities)
    return np.random.choice(range(num_cities), p=probabilities)

def ant_colony_optimize(coords, city_names):
    """Main ACO algorithm for solving the Traveling Salesman Problem."""
    n = len(coords)
    pheromone = np.full((n, n), INITIAL_PHEROMONE)
    distance_matrix = np.array([[euclidean_distance(coords[i], coords[j]) for j in range(n)] for i in range(n)])

    best_path, best_distance = None, float("inf")

    for iteration in range(MAX_ITERATIONS):
        all_paths, all_lengths = [], []

        for _ in range(NUM_ANTS):
            start = random.randint(0, n - 1)
            path = [start]
            visited = {start}

            for _ in range(n - 1):
                next_city = select_next_city(pheromone, distance_matrix, visited, path[-1])
                path.append(next_city)
                visited.add(next_city)

            length = total_path_length(coords, path)
            all_paths.append(path)
            all_lengths.append(length)

            if length < best_distance:
                best_distance, best_path = length, path

        # Pheromone update
        pheromone *= (1 - EVAPORATION_RATE)
        for path, length in zip(all_paths, all_lengths):
            deposit = PHEROMONE_CONSTANT / length
            for i in range(n):
                a, b = path[i], path[(i + 1) % n]
                pheromone[a][b] += deposit
                pheromone[b][a] += deposit  # symmetric update

        print(f"Iteration {iteration + 1}: Best = {best_distance:.2f}")

        if (iteration + 1) % 20 == 0 or iteration == MAX_ITERATIONS - 1:
            plot_tour(coords, city_names, best_path, best_distance, iteration + 1)

        # Early stopping if stagnation occurs
        if iteration > 10 and np.std(all_lengths) < 1e-3:
            print("Converged early — minimal improvement.")
            break

    return best_path, best_distance

# -----------------------------
# VISUALIZATION
# -----------------------------
def plot_tour(coords, names, path, length, iteration=None):
    """Plot the path connecting the cities."""
    ordered = np.array([coords[i] for i in path + [path[0]]])
    plt.figure(figsize=(8, 6))
    title = f"Best Tour Distance: {length:.2f}"
    if iteration:
        title += f" | Iteration: {iteration}"
    plt.title(title)
    plt.plot(ordered[:, 0], ordered[:, 1], '-o', color='navy', markersize=6)
    for i, name in enumerate(names):
        plt.annotate(name, (coords[i][0], coords[i][1]), fontsize=8)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

# -----------------------------
# MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":
    city_file = "./India_cities.txt"
    city_coords, city_names = load_city_coordinates(city_file)

    if len(city_coords) < 2:
        print("Insufficient valid city coordinates. Please check your input file.")
    else:
        best_route, best_len = ant_colony_optimize(city_coords, city_names)
        print(f"\nBest Path Distance: {best_len:.2f}")
        plot_tour(city_coords, city_names, best_route, best_len)
