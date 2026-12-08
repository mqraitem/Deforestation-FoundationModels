"""Ecoregion and biome of every tile (RESOLVE Ecoregions 2017, Dinerstein et al. 2017, BioScience),
for naming the k-means regions and stratifying results by biome (CPU, geopandas).

Download once (public, ~150 MB):
  mkdir -p data/external/ecoregions && cd data/external/ecoregions
  curl -LO https://storage.googleapis.com/teow2016/Ecoregions2017.zip && unzip Ecoregions2017.zip
Tiles whose centre falls in no polygon (rivers, estuaries) take the nearest ecoregion.
Writes artifacts/analysis/tile_ecoregions.csv (sample_id, split, region, eco_name, biome_name) and
prints, per region, its biomes and main ecoregions by share of tiles and of loss pixels.

  python ecoregions.py
"""
import argparse
import os

import geopandas as gpd
import pandas as pd

from forestloss import paths
from forestloss import protocol as P


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--shapefile", default=os.path.join(paths.REPO_ROOT, "data", "external", "ecoregions",
                                                       "Ecoregions2017.shp"))
    args = p.parse_args()

    tiles = pd.read_csv(os.path.join(paths.SPLIT_DIR, f"tiles_{args.split}.csv"))
    pts = gpd.GeoDataFrame(tiles, geometry=gpd.points_from_xy(tiles.lon, tiles.lat), crs="EPSG:4326")
    bbox = (tiles.lon.min() - 1, tiles.lat.min() - 1, tiles.lon.max() + 1, tiles.lat.max() + 1)
    eco = gpd.read_file(args.shapefile, bbox=bbox, columns=["ECO_NAME", "BIOME_NAME", "REALM"]).to_crs("EPSG:4326")
    joined = gpd.sjoin(pts, eco, how="left", predicate="within").drop_duplicates("sample_id")
    # Tile centres on rivers / estuaries fall in no polygon: take the nearest one (South America Albers, metres).
    miss = joined.index_right.isna()
    if miss.any():
        albers = "ESRI:102033"
        near = gpd.sjoin_nearest(pts[miss.to_numpy()].to_crs(albers), eco.to_crs(albers), how="left",
                                 distance_col="eco_distance_m").drop_duplicates("sample_id")
        print(f"{int(miss.sum())} tiles outside every ecoregion polygon: nearest one, at most "
              f"{near.eco_distance_m.max() / 1000:.1f} km away")
        joined = joined.set_index("sample_id")
        joined.update(near.set_index("sample_id")[["ECO_NAME", "BIOME_NAME"]])
        joined = joined.reset_index()
    out = joined[["sample_id", "split", "region", "cluster", "lat", "lon", "pos_px", "ECO_NAME", "BIOME_NAME"]].rename(
        columns={"ECO_NAME": "eco_name", "BIOME_NAME": "biome_name"})
    path = os.path.join(paths.ARTIFACTS_DIR, "analysis", "tile_ecoregions.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)

    print(f"tiles without an ecoregion: {out.eco_name.isna().sum()}")
    for r, g in out.groupby("region"):
        print(f"\n== R{r}: {len(g)} tiles, centre ({g.lat.mean():.1f}, {g.lon.mean():.1f})")
        by = lambda col: pd.DataFrame({"tiles": g[col].value_counts(normalize=True),
                                       "loss_px": g.groupby(col).pos_px.sum() / g.pos_px.sum()}).fillna(0)
        print(by("biome_name").sort_values("loss_px", ascending=False).round(2).to_string())
        print(by("eco_name").sort_values("loss_px", ascending=False).head(4).round(2).to_string())
    print(f"\nwrote {os.path.relpath(path, paths.REPO_ROOT)}")


if __name__ == "__main__":
    main()
