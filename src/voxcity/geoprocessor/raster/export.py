import numpy as np
import geopandas as gpd
from shapely.geometry import box
from pyproj import CRS, Transformer
from functools import lru_cache
from ...utils.orientation import ensure_orientation, ORIENTATION_NORTH_UP, ORIENTATION_SOUTH_UP


@lru_cache(maxsize=4)
def _get_transformer(src_epsg: int, dst_epsg: int) -> Transformer:
    return Transformer.from_crs(CRS.from_epsg(src_epsg), CRS.from_epsg(dst_epsg), always_xy=True)


def _project_grid_edges(min_lon, min_lat, max_lon, max_lat, rows, cols):
    transformer_to_mercator = _get_transformer(4326, 3857)
    transformer_to_wgs84 = _get_transformer(3857, 4326)

    min_x, min_y = transformer_to_mercator.transform(min_lon, min_lat)
    max_x, max_y = transformer_to_mercator.transform(max_lon, max_lat)

    cell_size_x = (max_x - min_x) / cols
    cell_size_y = (max_y - min_y) / rows

    x_edges = min_x + np.arange(cols + 1, dtype=np.float64) * cell_size_x
    y_edges = max_y - np.arange(rows + 1, dtype=np.float64) * cell_size_y

    return x_edges, y_edges, transformer_to_wgs84


def grid_to_geodataframe(grid_ori, rectangle_vertices, meshsize):
    """
    Converts a 2D grid to a GeoDataFrame with cell polygons and values.
    Output CRS: EPSG:4326
    """
    grid = ensure_orientation(grid_ori.copy(), ORIENTATION_NORTH_UP, ORIENTATION_SOUTH_UP)

    min_lon = min(v[0] for v in rectangle_vertices)
    max_lon = max(v[0] for v in rectangle_vertices)
    min_lat = min(v[1] for v in rectangle_vertices)
    max_lat = max(v[1] for v in rectangle_vertices)

    rows, cols = grid.shape

    x_edges, y_edges, transformer_to_wgs84 = _project_grid_edges(
        min_lon, min_lat, max_lon, max_lat, rows, cols
    )

    x_min = x_edges[:-1][None, :]
    x_max = x_edges[1:][None, :]
    y_max = y_edges[:-1][:, None]
    y_min = y_edges[1:][:, None]

    cell_min_lon, cell_min_lat = transformer_to_wgs84.transform(x_min, y_min)
    cell_max_lon, cell_max_lat = transformer_to_wgs84.transform(x_max, y_max)

    polygons = []
    values = []

    for i in range(rows):
        for j in range(cols):
            cell_poly = box(
                cell_min_lon[i, j],
                cell_min_lat[i, j],
                cell_max_lon[i, j],
                cell_max_lat[i, j],
            )
            polygons.append(cell_poly)
            values.append(grid[i, j])

    gdf = gpd.GeoDataFrame({'geometry': polygons, 'value': values}, crs=CRS.from_epsg(4326))
    return gdf


def grid_to_point_geodataframe(grid_ori, rectangle_vertices, meshsize):
    """
    Converts a 2D grid to a GeoDataFrame with point geometries at cell centers and values.
    Output CRS: EPSG:4326
    """
    import geopandas as gpd
    from shapely.geometry import Point

    grid = ensure_orientation(grid_ori.copy(), ORIENTATION_NORTH_UP, ORIENTATION_SOUTH_UP)

    min_lon = min(v[0] for v in rectangle_vertices)
    max_lon = max(v[0] for v in rectangle_vertices)
    min_lat = min(v[1] for v in rectangle_vertices)
    max_lat = max(v[1] for v in rectangle_vertices)

    rows, cols = grid.shape

    x_edges, y_edges, transformer_to_wgs84 = _project_grid_edges(
        min_lon, min_lat, max_lon, max_lat, rows, cols
    )

    x_centers = (x_edges[:-1] + x_edges[1:]) * 0.5
    y_centers = (y_edges[:-1] + y_edges[1:]) * 0.5
    x_center_grid, y_center_grid = np.meshgrid(x_centers, y_centers)
    center_lon, center_lat = transformer_to_wgs84.transform(x_center_grid, y_center_grid)

    points = []
    values = []
    for i in range(rows):
        for j in range(cols):
            points.append(Point(center_lon[i, j], center_lat[i, j]))
            values.append(grid[i, j])

    gdf = gpd.GeoDataFrame({'geometry': points, 'value': values}, crs=CRS.from_epsg(4326))
    return gdf

