## Introduction: Who Lives in the Danger Zone?

When a cyclone warning goes out, the first question in every emergency operations room is the same: how many people live where the water will come? A forecast map shows the storm. A census table shows the people. But the two rarely sit in the same file, and joining them by hand, village by village, takes days that nobody has during a warning.

That joining job is exactly what **geospatial analysis** does. It treats location as data. Instead of a spreadsheet column that says "Coastal: yes", you store the real position of each village, the real shape of the coastline and the real line of the river. Then you ask questions about where things are: which villages sit within 500 metres of the sea, how many people live inside that band, and which ones would join the list if the band were twice as wide.

This guide walks you through a first project with **GeoPandas**, the open-source Python library that adds maps and shapes to the familiar pandas table. We will overlay village points on a simple hazard zone, count the people exposed and produce a clean map and a table you can paste into a briefing note. Everything runs on a laptop with free tools, and every code block in this guide has been tested.

This guide comes from climate resilience work for Pacific island communities, so the example is a small island with a coastline, a river and seven villages. The same steps work for a river valley in Bangladesh, a delta in Nigeria or a coastal town anywhere else.

## You Do Not Need to Be a GIS Expert

If you have never opened a mapping program, that is fine. Geographic information systems (GIS) can look intimidating, with their own words for everything. You do not need to learn all of it to answer a planning question.

If you can load a CSV file into pandas, filter some rows and add up a column, you already have most of what you need. GeoPandas keeps the same table you know and adds one special column, called `geometry`, that holds a shape for each row. Everything else, from filtering to grouping to saving, works the way it does in pandas.

Ask yourself a simple question as you go: what would this look like on a paper map? If you can picture it, you can usually write it in a few lines of GeoPandas.

## What Geospatial Data Is

Before we write code, let us agree on a few words. You will see them in every tutorial, data portal and error message.

### Points, Lines and Polygons

Vector data, the kind GeoPandas works with, comes in three basic shapes:

- **Points** mark a single location, such as a village, a school, a clinic or a tide gauge.
- **Lines** follow a path, such as a river, a road or a coastline.
- **Polygons** enclose an area, such as an island, a district boundary or a hazard zone.

Each row in a GeoDataFrame has one of these shapes in its `geometry` column, plus ordinary columns such as a name and a population count.

### Coordinate Reference Systems

A shape is just a list of numbers. The **coordinate reference system (CRS)** tells the computer what those numbers mean. It is the single most important idea in this guide.

- **Geographic CRSs** store longitude and latitude in degrees. The most common one is WGS 84, known by its code **EPSG:4326**. Most downloads and GPS devices use it.
- **Projected CRSs** flatten the Earth onto a grid measured in metres (or feet). Distances and areas only make sense in one of these.

Here is why that matters. A degree of longitude is about 111 kilometres at the equator and shrinks to zero at the poles. If you ask for a 500 "unit" buffer around a coastline stored in degrees, you get a band 500 degrees wide, larger than the planet. Always move your data into a projected CRS in metres before you measure anything.

## What You Need Before You Start

You need Python 3.11 or newer (the current GeoPandas 1.2 release requires it) on your computer, or a free cloud notebook such as Google Colab. Install GeoPandas and the three optional packages we use for plotting:

```bash
pip install geopandas matplotlib folium mapclassify
```

If you use conda, the GeoPandas documentation recommends installing from the conda-forge channel:

```bash
conda install --channel conda-forge geopandas matplotlib folium mapclassify
```

GeoPandas brings its own helpers: **Shapely** for the shapes, **pyproj** for coordinate systems and **pyogrio** for reading and writing files. Check the install worked:

```python
import geopandas as gpd

print(gpd.__version__)
gpd.show_versions()  # lists every helper library and its version
```

The code in this guide uses GeoPandas 1.x. If you see an older 0.x version, upgrade first, because a few names used here (such as `union_all()` and `list_layers()`) arrived in version 1.0.

## Where to Find Open Data

For real projects you will need three things: settlement locations, population counts and the features that cause the hazard (coastline, rivers, low ground). Here are reliable open sources, with their licences. Always check the licence page before you publish a map.

| Source | What it gives you | Licence |
| :--- | :--- | :--- |
| **Natural Earth** | Coastlines, country outlines and major rivers at small scales | Public domain |
| **OpenStreetMap** (for example, country extracts from Geofabrik) | Villages, towns, rivers, roads, buildings | ODbL: credit "© OpenStreetMap contributors" |
| **Humanitarian Data Exchange (HDX)** | Admin boundaries, settlement lists and population datasets shared by governments and agencies | Varies by dataset: read each one |
| **Your national statistics office** | Census population by village or enumeration area | Varies: ask before publishing |

Natural Earth is too coarse for a single small island, so for local work OpenStreetMap and national data are usually the better fit.

To keep this guide runnable anywhere, even offline, we start with a made-up practice island. It is placed near Suva so the coordinates look realistic, but the island, the river, the villages and the population numbers are invented. Run this once to create the three files:

```python
import geopandas as gpd
from shapely.geometry import Point, Polygon, LineString

# A made-up practice island near Suva, in longitude and latitude (EPSG:4326)
island = Polygon([
    (178.40, -18.10), (178.46, -18.08), (178.52, -18.10),
    (178.54, -18.15), (178.50, -18.20), (178.43, -18.20),
    (178.39, -18.15), (178.40, -18.10),
])
river = LineString([(178.47, -18.12), (178.47, -18.16), (178.48, -18.199)])

villages = gpd.GeoDataFrame(
    {
        "name": ["West Point", "North Bay", "River Bend", "Hill Farm",
                 "East Cove", "Forest Camp", "River Mouth"],
        "population": [420, 310, 180, 650, 240, 530, 95],
    },
    geometry=[
        Point(178.403, -18.106), Point(178.46, -18.084), Point(178.47, -18.15),
        Point(178.475, -18.135), Point(178.53, -18.15), Point(178.45, -18.15),
        Point(178.481, -18.197),
    ],
    crs="EPSG:4326",
)

gpd.GeoDataFrame({"name": ["Practice Island"]}, geometry=[island], crs="EPSG:4326").to_file("island.geojson")
gpd.GeoDataFrame({"name": ["Practice River"]}, geometry=[river], crs="EPSG:4326").to_file("river.geojson")
villages.to_file("villages.geojson")
print("Saved island.geojson, river.geojson and villages.geojson")
```

Notice the order inside `Point(178.403, -18.106)`: longitude first, then latitude. That is x before y, and it trips up almost everyone at least once.

## Step-by-Step Implementation

Now we build the analysis, one step at a time. Put each block in the same script or notebook, in order.

### Step One: Load a Shapefile or GeoJSON

`gpd.read_file()` reads almost any vector format: GeoJSON, shapefile, GeoPackage, KML and more. For a shapefile, point it at the `.shp` file and keep the other files (`.shx`, `.dbf`, `.prj`) in the same folder.

```python
import geopandas as gpd
import pandas as pd

island = gpd.read_file("island.geojson")
river = gpd.read_file("river.geojson")
villages = gpd.read_file("villages.geojson")

print(villages.head())
print(villages.geom_type.unique())  # Point is the only type
print(len(villages), "villages, total population", villages["population"].sum())
```

You should see a table with `name`, `population` and `geometry` columns, seven villages and a total of 2,425 people. Always look at your data first. If the population column is text rather than numbers, or some rows have no geometry, fix that before you go further.

### Step Two: Check and Set the CRS, Then Reproject to Metres

First, check what each layer says about itself:

```python
print(island.crs, river.crs, villages.crs)  # EPSG:4326 for all three
```

If a layer prints `None`, the file carried no CRS information, which often happens with CSV files or shapefiles missing their `.prj` file. If you know the numbers are longitude and latitude, tell GeoPandas so with `set_crs()`. This only labels the data; it does not move anything:

```python
# Only if .crs printed None and you know the data is in longitude and latitude
villages = villages.set_crs("EPSG:4326")
```

Now reproject every layer into a CRS measured in metres with `to_crs()`. This one does recalculate the coordinates. For Fiji, the national grid **EPSG:3460 (Fiji 1986 / Fiji Map Grid)** covers all the main island groups, including those across the 180° line. Elsewhere, GeoPandas can suggest a suitable UTM zone for you:

```python
print(villages.estimate_utm_crs())  # suggests EPSG:32760 (UTM zone 60S) here

crs_m = "EPSG:3460"  # Fiji Map Grid, in metres
island_m = island.to_crs(crs_m)
river_m = river.to_crs(crs_m)
villages_m = villages.to_crs(crs_m)

print(island_m.crs.axis_info[0].unit_name)  # metre
print("Island area (km2):", round(island_m.area.iloc[0] / 1_000_000, 1))  # 157.5
```

The area check is a quick sanity test. If an island you know is about 150 square kilometres comes out as 0.01 or 9 million, the CRS is wrong.

### Step Three: Buffer the Coastline and River to Build a Hazard Zone

A **buffer** is the area within a set distance of a shape. We will build a simple screening zone: land within 500 metres of the coast, plus land within 200 metres of the river.

```python
coastline = island_m.boundary        # the island's outline as a line
coast_band = coastline.buffer(500)   # 500 m on both sides of the coastline
river_band = river_m.buffer(200)     # 200 m on both sides of the river

# Merge both bands into one shape, then keep only the part on land
zone_shape = pd.concat([coast_band, river_band]).union_all()
zone = gpd.GeoDataFrame({"hazard": ["Coast and river zone"]}, geometry=[zone_shape], crs=crs_m)
zone = gpd.overlay(zone, island_m[["geometry"]], how="intersection")

print("Hazard zone area (km2):", round(zone.area.sum() / 1_000_000, 2))  # 25.78
```

Three things are happening here. `boundary` turns the island polygon into its coastline. `buffer()` grows each line into a band, on both the land and sea sides. `overlay(..., how="intersection")` trims the band to the island, because nobody lives in the sea half of it.

Where do 500 and 200 metres come from? In this guide they are placeholders. In a real project, take them from your country's planning rules, a coastal setback policy or advice from your hydrology team, and write the source next to the number.

### Step Four: Use a Spatial Join to Find the Settlements Inside

A normal join matches rows on a shared key, such as a village code. A **spatial join** matches rows on location: it attaches the zone's attributes to every village that sits inside it.

```python
exposed = gpd.sjoin(villages_m, zone, how="inner", predicate="within")
print(exposed[["name", "population", "hazard"]])
```

The output lists four villages:

```text
          name  population                hazard
0   West Point         420  Coast and river zone
1    North Bay         310  Coast and river zone
2   River Bend         180  Coast and river zone
6  River Mouth          95  Coast and river zone
```

The `predicate` decides what counts as a match. `"within"` means the village point lies inside the zone. `"intersects"` also counts points exactly on the edge, which matters when villages are stored as polygons that straddle the boundary.

### Step Five: Sum the Population into a Table

Now turn the match into numbers a decision-maker can use. Flag each village, then group:

```python
villages_m["in_zone"] = villages_m.index.isin(exposed.index)

summary = villages_m.groupby("in_zone").agg(
    villages=("name", "count"),
    people=("population", "sum"),
)
print(summary)

total = villages_m["population"].sum()
at_risk = exposed["population"].sum()
print(f"{at_risk} of {total} people ({at_risk / total:.0%}) live inside the zone.")
```

The result: 4 of 7 villages, and 1,005 of 2,425 people (41%), live inside the zone. Three villages, with 1,420 people, are outside it.

Distance is also worth recording, because it shows how close a village outside the zone came:

```python
villages_m["coast_m"] = villages_m.distance(coastline.iloc[0]).round(0)
print(villages_m[["name", "in_zone", "coast_m"]])
```

East Cove sits 840 metres from the sea. It is outside a 500 metre zone, but inside a 1 kilometre one.

### Step Six: Plot a Clean Map, and an Interactive One

A static map is what goes into a report. Draw the layers from the bottom up: land, zone, river, then villages.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 8))
island_m.plot(ax=ax, color="#f3efe0", edgecolor="#555555")
zone.plot(ax=ax, color="#7fb3d5", alpha=0.5)
river_m.plot(ax=ax, color="#2e86c1", linewidth=2)
villages_m.plot(ax=ax, color="#999999", markersize=40)
villages_m[villages_m["in_zone"]].plot(ax=ax, color="#e67e22", markersize=60)

for x, y, label in zip(villages_m.geometry.x, villages_m.geometry.y, villages_m["name"]):
    ax.annotate(label, xy=(x, y), xytext=(4, 4), textcoords="offset points", fontsize=9)

ax.set_title("Villages inside the coast and river hazard zone")
ax.set_axis_off()
plt.savefig("hazard_map.png", dpi=200, bbox_inches="tight")
```

Orange dots are exposed villages and grey dots are outside the zone. Keep colours few and meaningful, and add a plain title that says what the reader is looking at.

For your own exploration, or to share with colleagues, `.explore()` builds an interactive web map on top of street map tiles. You can zoom, pan and hover over a village to see its details:

```python
import folium

m = zone.explore(color="#7fb3d5", name="Hazard zone")
villages_m.explore(
    m=m,
    column="in_zone",
    cmap=["#999999", "#e67e22"],
    tooltip=["name", "population"],
    marker_kwds={"radius": 6},
    name="Villages",
)
folium.LayerControl().add_to(m)
m.save("hazard_map.html")  # open this file in any web browser
```

In a Jupyter notebook, simply putting `m` on the last line of a cell shows the map inline. The background tiles come from OpenStreetMap, so keep the credit that appears in the corner if you publish a screenshot.

### Step Seven: Export for a Report

Finally, save what you made so others can check and reuse it. A CSV is best for tables. A **GeoPackage** (`.gpkg`) holds several map layers in one file and opens in QGIS, ArcGIS and GeoPandas alike.

```python
# A table for the briefing note or a spreadsheet
exposed[["name", "population", "hazard"]].to_csv("exposed_villages.csv", index=False)

# All the map layers in one file
villages_m.to_file("hazard_analysis.gpkg", layer="villages")
zone.to_file("hazard_analysis.gpkg", layer="hazard_zone")

print(gpd.list_layers("hazard_analysis.gpkg"))
```

Prefer GeoPackage to shapefiles for new work. Shapefiles cut column names to ten characters and split one layer across several files that are easy to lose.

## Worked Example: Reading the Results Like a Planner

Numbers alone do not make a decision. Here is how to read the output and turn it into something useful.

### Test How Sensitive Your Answer Is

Change one number and run the script again. With a 1 kilometre coastal band instead of 500 metres, East Cove (240 people) joins the list, and the total rises from 1,005 to 1,245 people, about 51% of the island. That change is the real finding: the answer depends heavily on a distance someone chose. Report both numbers, and say where each distance came from.

### Avoid Counting People Twice

Suppose you keep the coast and river as separate zones so you can report them apart. A village near a river mouth will fall into both:

```python
coast = gpd.GeoDataFrame({"hazard": ["Coast"]}, geometry=coast_band.values, crs=crs_m)
riv = gpd.GeoDataFrame({"hazard": ["River"]}, geometry=river_band.values, crs=crs_m)
zones = pd.concat([coast, riv], ignore_index=True)

both = gpd.sjoin(villages_m, zones, how="inner", predicate="within")
print(both.groupby("hazard")["population"].sum())  # Coast 825, River 275

print("Naive total:", both["population"].sum())                                # 1100: wrong
print("Unique total:", both[~both.index.duplicated()]["population"].sum())   # 1005: right
```

River Mouth appears twice, once for each hazard. Per-hazard totals are fine to report, but the overall total must count each village once.

### Write the Sentence for the Briefing Note

A good summary line gives the number, the method and the limit in one go: "About 1,005 people in 4 of 7 villages live within 500 m of the coast or 200 m of the river. This is a distance-based screening, not a flood model." Decision-makers remember the first number they read, so make sure it carries its caveat.

## Moving From Practice Data to Real Data

When you swap in real data, the code barely changes. What changes is the care you take with each input.

### Settlements and Population

OpenStreetMap often has village points tagged as `place=village` or `place=hamlet`, but rarely with reliable populations. Join census counts to the points using an official village or enumeration area code where one exists, rather than matching on names, because spellings vary. Where you only have population for larger areas, say so in your report rather than guessing a split.

### The 180° Line

Fiji crosses the 180° meridian. In longitude and latitude, the Lau Group sits at around −179° while Viti Levu sits at around +178°, so a plain plot in EPSG:4326 stretches the country across the whole width of the map. Reprojecting to EPSG:3460 before plotting or measuring fixes this. The same issue affects Kiribati, the far east of Russia and the western Aleutian Islands of Alaska.

### Coastlines at the Right Detail

A coastline drawn for a world map can be hundreds of metres off along a small island, which is bigger than the buffer itself. Use the most detailed coastline you can get, and look at it over satellite imagery in `.explore()` before trusting it.

## How This Can Later Feed AI Risk Models

This project is a foundation for AI work, not a replacement for it. The table you built is exactly the kind of input that machine learning risk models need.

- **Features for a model:** distance to the coast, distance to the nearest river, whether a village sits in the zone, and later elevation and building counts, are all columns you can compute with the same tools and feed into a classifier or a regression.
- **Labels from past events:** if your disaster office records which villages were flooded in past cyclones, a spatial join links those records to your village points, giving you training labels.
- **Checking AI outputs:** when a model or a satellite-based AI service produces a flood extent, a spatial join against your village layer tells you, in seconds, who that extent touches. This is a good habit for checking any AI map against what people on the ground know.

Start with the simple overlay. A model that cannot beat a 500 metre buffer is not adding much, so the buffer also becomes your baseline.

## Honest Limits of This Approach

A clean map can look more certain than it is. Be open about what this method does and does not tell you.

### A Buffer Is Not a Flood Model

Water does not stop at a neat line 500 metres inland. Real flooding depends on ground height, slope, storm surge, tides, rainfall, drainage and mangroves. A village on a cliff 300 metres from the sea may be safe, while one 2 kilometres up a low river valley may not be. Treat a buffer as a first screening that tells you where to look harder, and use flood models or hazard maps from your meteorological or disaster office for decisions.

### Data Is Patchy for Small Islands

Outer islands are often the worst mapped. Villages may be missing from open data, populations may be years old and coastlines may be coarse. Missing villages never show up as exposed, which means a map can quietly under-count the most remote people. Record what data you used, its date and its gaps.

### Communities Should Have a Say

The people in those orange dots know where the water reached in past cyclones, which paths flood first and where the elders say not to build. Share the draft map with village leaders and local officials before it shapes any relocation or funding decision. A map made about a community, without it, can damage trust that took years to build.

## Common Mistakes

1. **Mixing CRSs.** Joining a layer in degrees with one in metres returns no matches, or nonsense. GeoPandas warns you; do not ignore it. Check `.crs` on every layer and reproject them all to the same one.
2. **Treating degrees as metres.** Buffering or measuring in EPSG:4326 gives a warning that results are "likely incorrect" and a zone hundreds of degrees wide. Reproject first.
3. **Using `set_crs()` when you meant `to_crs()`.** `set_crs()` only labels the data; `to_crs()` converts it. Labelling degrees as metres puts your island in the wrong ocean.
4. **Swapping longitude and latitude.** Shapely expects x (longitude) first. If your points land near Antarctica or in the Indian Ocean, check the order.
5. **Counting people twice.** Overlapping zones repeat villages in a spatial join. De-duplicate before summing a total.
6. **Forgetting to clip the buffer.** A coastal buffer covers sea as well as land. Clip it to the land before reporting areas.
7. **Hiding the assumptions.** A total with no buffer distance, data source or date attached will be quoted without them. Put all three under every map and table.

## Action Checklist

1. Install GeoPandas, Matplotlib, Folium and mapclassify, and confirm `gpd.__version__` shows a 1.x version.
2. Run the practice island script and check you get 1,005 of 2,425 people in the zone.
3. Find open data for your area and note the licence of every layer.
4. Load each layer, look at the first rows and check its `.crs`.
5. Reproject every layer to one CRS in metres and sanity-check an area you know.
6. Choose buffer distances from a written source and record that source.
7. Build the zone, clip it to land and run the spatial join.
8. Summarise the population, de-duplicate overlaps and test a second distance.
9. Make a static map for the report and an interactive map for colleagues.
10. Export a CSV and a GeoPackage, and share the draft with the communities it describes.

## Key Takeaways

- GeoPandas adds a `geometry` column to a pandas table, so mapping questions become filters, joins and sums you already know.
- The coordinate reference system decides what your numbers mean: store in degrees if you like, but always measure in metres.
- A buffer plus a spatial join answers "who lives within this distance of that hazard" in a few lines of code.
- Sensitivity tests and de-duplication turn a quick count into an honest one.
- A buffer is a screening tool, not a flood model, and the communities on the map should help check it.

## Wrapping Up

You now have a complete, repeatable workflow: load the layers, fix the coordinate system, build a zone, join, count, map and export. The first time takes an afternoon. The second time, with a new island or a new hazard, takes minutes, and that speed is what matters when a warning is already on the radio.

Try it next on your own district with OpenStreetMap villages and your latest census counts, then sit down with someone who lives there and ask what the map got wrong. Save this guide for your next planning project, and share it with a colleague who still counts villages by hand.
