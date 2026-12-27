## Introduction: Watching the Steppe Turn Green from 786 Kilometres Up

**Every spring, herders across Mongolia ask the same question: where is the grass coming back first?** A herder answers it by riding out and looking. A satellite answers it for every 10 by 10 metre patch of the country, every few days, for free. The tool that turns those satellite pictures into an answer is a simple number called **NDVI**, the Normalised Difference Vegetation Index.

In remote sensing, most projects start with NDVI before any machine learning model is involved, and the steppe around Ulaanbaatar is the landscape I use as an example throughout. It is the "hello world" of satellite analysis: small enough to compute in a few lines, useful enough that drought agencies, crop insurers and pasture researchers rely on it every week.

In this guide you will build your first vegetation map. We will take a small piece of grazing land on the Tuul River floodplain, west of Ulaanbaatar, find free **Sentinel-2** images of it, measure how green it is, see how it greened up between June and August, and turn the whole season into a time series. Every code block in this guide was run on real 2026 data before publishing.

My rule for this kind of work is simple: look from far away first, then come closer. We will start with how a satellite sees, then zoom in to a single pixel.

## Who This Guide Is for and What You Need

This guide is for beginners who can write a little Python, such as loading a library, calling a function and printing a result. You do not need any background in remote sensing, GIS or machine learning. If you have done the first lessons of any pandas or NumPy tutorial, you are ready.

By the end you will have searched a satellite catalogue, loaded only the data you need, removed clouds, computed NDVI, made a change map and saved a cloud-free composite as a GeoTIFF you can open in QGIS or share with a colleague.

### What to Install

You need Python 3.10 or newer and an internet connection. No account or API key is needed for the main path in this guide. Create a fresh environment and install three packages:

```bash
python -m venv ndvi-env
source ndvi-env/bin/activate      # on Windows: ndvi-env\Scripts\activate
pip install pystac-client odc-stac matplotlib
```

**pystac-client** searches satellite catalogues. **odc-stac** loads the images into an **xarray** dataset, a labelled array with time, y and x dimensions. **matplotlib** draws the maps. Installing odc-stac also brings in xarray, NumPy and rasterio, which read the image files. If you later try the Microsoft Planetary Computer catalogue or the stackstac loader mentioned below, install `planetary-computer` or `stackstac` then. A Jupyter notebook is the most comfortable place to run the steps, but a plain script works too.

## How Satellites See the Land

Before writing code, ask yourself a question: when you look at a field, what are you actually seeing? You are seeing sunlight that bounced off the plants and reached your eyes. A satellite camera does the same thing, only it measures many more colours than your eyes can.

### Bands: Light Split into Separate Colours

Sentinel-2 carries a camera called the MultiSpectral Instrument. It records 13 **bands**, each one a separate image of the same place in a narrow range of wavelengths. Some bands are colours you know, such as blue, green and red. Others are invisible to us, such as near-infrared and shortwave infrared.

Each pixel in each band stores **reflectance**: the share of incoming sunlight that the surface reflected, from 0 (none) to 1 (all of it). A fresh snowfield reflects a lot of visible light. Deep water reflects very little.

### Why Red and Near-Infrared Tell You About Plants

Healthy leaves do two things at once. The chlorophyll in them absorbs most red light, because plants use it for photosynthesis. The cell structure inside the leaves reflects a large share of near-infrared light. So a healthy plant looks dark in the red band and bright in the near-infrared band.

Bare soil does not show that contrast: it reflects red and near-infrared at fairly similar levels. NDVI turns this difference into one number per pixel:

```text
NDVI = (NIR - Red) / (NIR + Red)
```

The result always falls between -1 and +1. Dense green vegetation pushes it up, bare ground keeps it low, and water, snow and clouds usually push it below zero. Dividing by the sum makes the number comparable between bright and dark days.

### Pixels, Tiles and Revisit Times

On Sentinel-2, the red band (B04) and the near-infrared band (B08) both have **10 metre pixels**. One pixel is about the size of a small yurt camp. The scene classification layer we will use for clouds has 20 metre pixels.

The images are cut into tiles of about 110 by 110 kilometres on a fixed grid. Sentinel-2 normally flies as a pair of satellites, which together pass over any place on the equator every five days. Places further north are seen more often because neighbouring orbits overlap. ESA also kept the older Sentinel-2A satellite flying in an extended campaign alongside Sentinel-2B and Sentinel-2C, which it has prolonged to the end of 2026, so you will see scene names starting with S2A, S2B and S2C. For my test area I found a usable image every few days.

## Where the Free Data Lives

Sentinel-2 is part of the European Union's Copernicus programme, and the data is free for anyone to use. You do not have to download huge files any more. Cloud platforms store the images in formats you can read piece by piece, and they publish searchable catalogues.

### STAC in One Paragraph

**STAC**, the SpatioTemporal Asset Catalog, is a common format for describing satellite data. A catalogue contains **collections** (for example, "Sentinel-2 Level-2A"). A collection contains **items**, one per scene, each with a date, a footprint, properties such as cloud cover, and **assets**, which are links to the actual band files. Because the format is shared, the same Python code can search different providers with small changes.

### Three Free Catalogues Compared

| Catalogue | STAC address | Sentinel-2 collection | Account needed? |
|---|---|---|---|
| Earth Search (Element 84, on AWS) | `https://earth-search.aws.element84.com/v1` | `sentinel-2-c1-l2a` | No |
| Microsoft Planetary Computer | `https://planetarycomputer.microsoft.com/api/stac/v1` | `sentinel-2-l2a` | No, but links must be signed |
| Copernicus Data Space Ecosystem | `https://stac.dataspace.copernicus.eu/v1` | `sentinel-2-l2a` | Free account to read the files |

I use **Earth Search** in this guide because it needs no account and its band files are cloud-optimised GeoTIFFs that odc-stac reads directly. Its `sentinel-2-c1-l2a` collection is the reprocessed "Collection 1" version. All three catalogues hold **Level-2A** data, which means the images are already corrected for the atmosphere and give surface reflectance. That is the level you want for NDVI.

The Copernicus Data Space Ecosystem is the official ESA source and is excellent for larger projects, but reading its files requires credentials, which is one step too many for a first project.

## Step One: Define Your Area of Interest as GeoJSON

Every satellite project starts with a question about a place. Ours is a rectangle of about 5 by 5.5 kilometres where the Tuul River winds through meadows, with dry steppe slopes to the north. Keep your first area small. Small areas load in seconds; whole tiles take gigabytes.

An area of interest is just a polygon written in **GeoJSON**, with coordinates as longitude, then latitude, in degrees. The first and last point must be the same to close the ring:

```python
import json

aoi = {
    "type": "Polygon",
    "coordinates": [[
        [106.20, 47.70], [106.27, 47.70], [106.27, 47.75],
        [106.20, 47.75], [106.20, 47.70]
    ]]
}

with open("pasture.geojson", "w") as f:
    json.dump({"type": "Feature", "properties": {"name": "pasture"}, "geometry": aoi}, f)
```

To use your own place, draw a rectangle on geojson.io or in QGIS and copy its coordinates. Longitude comes first. Swapping the order is the most common beginner bug, and it will quietly send your search to the wrong side of the planet.

## Step Two: Search for Scenes by Date and Cloud Cover with pystac-client

Now we ask the catalogue: which Sentinel-2 scenes cover my rectangle during the 2026 growing season, with less than 40 percent cloud?

```python
from pystac_client import Client

catalog = Client.open("https://earth-search.aws.element84.com/v1")
search = catalog.search(
    collections=["sentinel-2-c1-l2a"],
    intersects=aoi,
    datetime="2026-05-01/2026-09-30",
    query={"eo:cloud_cover": {"lt": 40}},
)
items = search.item_collection()
print(f"Found {len(items)} scenes")
for item in list(items)[:5]:
    print(item.datetime.date(), item.id, round(item.properties["eo:cloud_cover"], 1))
```

### Reading the Results

Each line shows a date, a scene ID and its cloud cover. The ID tells you a lot: `S2A_T48TWT_20260826T040207_L2A` means Sentinel-2A, grid tile 48TWT, from a pass on 26 August 2026 whose recording began at 04:02 UTC, processed to Level-2A. My search found 42 scenes. Nothing has been downloaded yet. You only have the catalogue entries, which are tiny.

Some dates appear twice. In 2026 two satellites sometimes passed over my rectangle on the same day, and if your rectangle sits on the edge between two tiles, you also get two items per date. That is fine, because the loader in the next step joins them into one day.

### Tile Cloud Cover Is Not Your Cloud Cover

The `eo:cloud_cover` value describes the whole 110 kilometre tile, not your small rectangle. A tile can be 35 percent cloudy while your pasture is perfectly clear, or 5 percent cloudy with that one cloud sitting exactly on your field. So use a loose filter here and do the real cloud check per pixel in Step Four.

## Step Three: Load Only the Bands You Need with odc-stac

Now we load pixels. We need only three bands: `red` (B04), `nir` (B08) and `scl`, the scene classification layer. The `geopolygon` argument crops to our rectangle, so only a few megabytes travel over the network instead of whole tiles.

```python
import odc.stac

ds = odc.stac.load(
    items,
    bands=["red", "nir", "scl"],
    geopolygon=aoi,
    resolution=10,
    groupby="solar_day",
    chunks={},
)
print(ds)
ds = ds.compute()
```

`resolution=10` gives 10 metre pixels, so the 20 metre `scl` band is resampled to match. `groupby="solar_day"` merges scenes captured on the same day, such as two neighbouring tiles. `chunks={}` makes the load lazy, and `.compute()` then fetches everything at once. For my rectangle this took about a minute and turned 42 scenes into 35 days of 565 by 535 pixels.

The printout shows the coordinates are in metres, in the UTM zone of the tile (here EPSG:32648, UTM zone 48N). That is useful: distances and areas are now easy to measure.

If you prefer **stackstac**, its `stackstac.stack()` function does the same job and returns a single DataArray. Pick one loader and stick with it for your first project.

### Turning Stored Numbers into Reflectance

The files store whole numbers, not reflectance, to save space. To get reflectance you multiply by a scale and add an offset. Since ESA's processing baseline 04.00 in January 2022, Level-2A data includes an offset of -1000 in the stored numbers, which works out as:

```python
red = ds["red"].where(ds["red"] > 0) * 0.0001 - 0.1
nir = ds["nir"].where(ds["nir"] > 0) * 0.0001 - 0.1
```

The `.where(... > 0)` part turns the value 0, which means "no data", into a gap. Do not guess these numbers for other collections. Check them in the item itself:

```python
print(items[0].assets["red"].extra_fields["raster:bands"])
# [{'nodata': 0, 'data_type': 'uint16', 'spatial_resolution': 10, 'scale': 0.0001, 'offset': -0.1}]
```

## Step Four: Mask Clouds with the Scene Classification Layer

Clouds are bright in both red and near-infrared, and their NDVI sits near zero or below. Left in your data, a single cloud makes a green meadow look like bare ground. The Level-2A product comes with a ready-made answer: the **scene classification layer (SCL)**, which labels every pixel.

### The SCL Classes You Need

| SCL value | Meaning | Keep for NDVI? |
|---|---|---|
| 0 | No data | No |
| 1 | Saturated or defective | No |
| 2 | Dark area pixels or topographic shadow | No |
| 3 | Cloud shadows | No |
| 4 | Vegetation | Yes |
| 5 | Not vegetated (bare soil, rock) | Yes |
| 6 | Water | Yes |
| 7 | Unclassified | Yes, with care |
| 8 | Cloud, medium probability | No |
| 9 | Cloud, high probability | No |
| 10 | Thin cirrus | No |
| 11 | Snow or ice | No (for a growing-season study) |

We keep classes 4 to 7 and turn everything else into gaps:

```python
CLEAR = [4, 5, 6, 7]
clear = ds["scl"].isin(CLEAR)
red = red.where(clear)
nir = nir.where(clear)
```

### Dropping Mostly Cloudy Days

A day that is 80 percent masked is not worth much. Measure how much of the rectangle is clear on each day and keep only the good ones:

```python
clear_share = clear.mean(dim=["y", "x"])
for t, share in zip(ds.time.values, clear_share.values):
    print(str(t)[:10], f"{share:.0%} clear")

keep = clear_share >= 0.8
red = red.sel(time=keep)
nir = nir.sel(time=keep)
print("kept", int(keep.sum()), "of", ds.sizes["time"])
```

In my run, 13 of the 35 days passed the 80 percent test. Summer in central Mongolia brings afternoon storm clouds, and the satellites pass in the late morning, so many days are partly cloudy. This is normal. It is why we search a whole season and not a single week.

## Step Five: Compute NDVI and Interpret the Values

This is the moment the whole guide has been building towards. One line of maths, applied to every pixel on every day:

```python
ndvi = (nir - red) / (nir + red)
ndvi = ndvi.clip(-1, 1)
```

### Drawing Your First Vegetation Map

Pick one clear day and draw it with a brown-to-green colour scale:

```python
import matplotlib.pyplot as plt

one = ndvi.sel(time="2026-08").isel(time=0)
fig, ax = plt.subplots(figsize=(7, 6))
one.plot(ax=ax, cmap="RdYlGn", vmin=0, vmax=0.8, cbar_kwargs={"label": "NDVI"})
ax.set_title(f"NDVI on {str(one.time.values)[:10]}")
ax.set_aspect("equal")
plt.savefig("ndvi_map.png", dpi=150, bbox_inches="tight")
print(one.quantile([0.05, 0.5, 0.95]).values)
```

On 26 August 2026 my map showed exactly what a herder would tell you. The old river channels and meadows on the floodplain glowed dark green, with NDVI around 0.6 to 0.75. The dry slopes to the north were orange, around 0.2 to 0.3. The median across the rectangle was 0.38. Before you read on, look at your own map and ask: where would you graze animals in late August?

### What the Numbers Mean

NDVI values are rules of thumb, not fixed borders. They shift with soil colour, season and the sensor. Still, these ranges are a sensible starting point for steppe and farmland:

| NDVI range | What it usually is |
|---|---|
| Below 0 | Water, snow, ice or leftover cloud |
| 0 to 0.15 | Bare soil, rock, roads, dry riverbeds, buildings |
| 0.15 to 0.3 | Sparse steppe, dry or heavily grazed grassland |
| 0.3 to 0.5 | Moderate grassland, shrubs, young crops |
| 0.5 to 0.9 | Dense green growth: irrigated crops, wet meadows, forest |

Two cautions. First, NDVI "saturates": above about 0.8 it stops rising much even as vegetation gets denser. Second, a low value does not tell you why. Grass can be short because of drought, overgrazing or a late spring, and NDVI alone cannot separate those.

## Step Six: Compare Two Dates and Make a Change Map

One map tells you where it is green. Two maps tell you what changed. We pick the clearest day in June and the clearest day in August, then subtract:

```python
def clearest(month):
    scenes = ndvi.sel(time=month)
    best = int(scenes.count(dim=["y", "x"]).argmax("time"))
    return scenes.isel(time=best)

early = clearest("2026-06")
late = clearest("2026-08")
change = late - early

print(f"Median change: {float(change.median()):+.2f}")
print(f"Share greener by 0.1 or more: {float((change >= 0.1).mean()):.0%}")
print(f"Share browner by 0.1 or more: {float((change <= -0.1).mean()):.0%}")
```

Then draw it with a colour scale that is brown for loss and blue-green for gain, centred on zero:

```python
fig, ax = plt.subplots(figsize=(7, 6))
change.plot(ax=ax, cmap="BrBG", vmin=-0.3, vmax=0.3, cbar_kwargs={"label": "NDVI change"})
ax.set_title(f"NDVI change, {str(early.time.values)[:10]} to {str(late.time.values)[:10]}")
ax.set_aspect("equal")
plt.savefig("ndvi_change.png", dpi=150, bbox_inches="tight")
```

My clearest days were 10 June and 26 August. The median change was +0.08, and 40 percent of the rectangle gained 0.1 or more, almost all of it on the floodplain. Almost nothing lost greenness. The steppe slopes on the north side barely moved.

### Making the Comparison Fair

A change map is only fair if both days are comparable. Use the same area, the same pixel size and the same cloud mask, and prefer dates from the same time of day, which Sentinel-2 gives you automatically. For year-to-year comparisons, compare the same weeks in each year, because the steppe has a strong seasonal cycle.

## Step Seven: A Monthly NDVI Time Series and a Median Composite

Single days are noisy. Leftover haze, a missed cloud edge or a recent rain shower can all nudge NDVI. Two simple tools smooth that out.

### The Monthly Time Series

Group the clear days by month, take the median of each pixel, then the median across the rectangle:

```python
monthly = ndvi.resample(time="1MS").median()
series = monthly.median(dim=["y", "x"])
for t, v in zip(series.time.values, series.values):
    print(str(t)[:7], round(float(v), 2))

fig, ax = plt.subplots(figsize=(7, 3.5))
series.plot(ax=ax, marker="o")
ax.set_ylabel("Median NDVI")
plt.savefig("ndvi_series.png", dpi=150, bbox_inches="tight")
```

My 2026 series read: May 0.26, June 0.24, July 0.26, August 0.38, September 0.33. The pasture stayed flat for three months and greened up sharply in August. That single line is the kind of evidence a pasture officer can put in a report.

### The Median Composite and Saving a GeoTIFF

A **median composite** takes, for every pixel, the middle value across many days. Clouds that slipped past the mask on one day get outvoted by the clear days. Here is a peak-season composite for July and August, saved as a cloud-optimised GeoTIFF:

```python
composite = ndvi.sel(time=slice("2026-07-01", "2026-08-31")).median(dim="time")
composite.odc.write_cog("ndvi_jul_aug_2026.tif", overwrite=True)
```

Open the file in QGIS and it lands in the right place on the map, because the coordinate system travels with it.

## Where AI Comes in Next

NDVI is a hand-made feature: one formula, two bands. Machine learning starts where one formula is not enough.

### Land-Cover Classification

Instead of one index, give a model all the bands, plus NDVI and its monthly values, and ask it to label each pixel as grassland, cropland, water, bare ground or settlement. A random forest from scikit-learn is a good first model. You draw a few hundred training points by hand, and the model learns the rest. Your monthly NDVI series from Step Seven makes an excellent input, because crops, meadows and steppe each have a different seasonal curve.

### Segmentation with Deep Learning

Segmentation models, such as a U-Net, look at the shapes and textures around each pixel, not only its own values. They can outline fields, river channels or degraded patches. Pretrained geospatial foundation models now make this possible with far fewer labelled examples than a few years ago. Learn NDVI first, though: when a model gives a strange answer, the first thing you will check is the NDVI map.

## Common Mistakes

These are the mistakes beginners make most often, and each one quietly produces a map that looks fine but is wrong.

### Forgetting the Scale and Offset

→ **The Mistake:** Computing NDVI straight from the stored numbers, or using only the 0.0001 scale and forgetting the -0.1 offset of newer processing baselines.

→ **The Fix:** Convert to reflectance first, using the scale and offset listed in each item's `raster:bands`. Without the offset, NDVI comes out too low, worst over dark surfaces.

### Trusting the Cloud Mask Blindly

→ **The Mistake:** Assuming the SCL caught every cloud and every **cloud shadow**. Shadows are dark in both bands and can produce odd NDVI values. Thin haze at cloud edges is often missed.

→ **The Fix:** Mask class 3 (cloud shadows) as well as clouds, drop mostly cloudy days and prefer median composites over single days.

### Mixing Snow into the Season

→ **The Mistake:** Including early spring or late autumn days when snow covers the steppe, then reading the negative NDVI as "dead grass".

→ **The Fix:** Mask SCL class 11 and keep your date range inside the snow-free season. In central Mongolia, snow can fall in May and September.

### Getting the Coordinates Wrong

→ **The Mistake:** Writing latitude before longitude, or measuring distances in degrees.

→ **The Fix:** GeoJSON is always longitude, latitude. Do measurements on the loaded data, which is already in metres in its UTM **CRS** (coordinate reference system).

### Comparing Different Collections

→ **The Mistake:** Building a time series that mixes data from different collections or catalogues, each with slightly different processing.

→ **The Fix:** Use one collection for one analysis. The Collection 1 data on Earth Search was reprocessed so the archive is more consistent from year to year.

## Action Checklist for Your First Vegetation Map

1. Install pystac-client, odc-stac and matplotlib in a fresh environment.
2. Draw a small area of interest, a few kilometres across, and save it as GeoJSON with longitude first.
3. Search one growing season with a loose tile cloud filter, such as under 40 percent.
4. Load only `red`, `nir` and `scl`, cropped to your area, at 10 metres.
5. Convert the stored numbers to reflectance with the scale and offset from the item metadata.
6. Mask everything except SCL classes 4 to 7, and drop days less than 80 percent clear.
7. Compute NDVI, draw one map and check it against what you know of the ground.
8. Make a change map between the clearest days of two months.
9. Build a monthly median series and a peak-season median composite.
10. Save the composite as a GeoTIFF and open it in QGIS to confirm it sits in the right place.

## Key Takeaways

- **NDVI** compares near-infrared and red reflectance; healthy plants reflect much more near-infrared than red, so they score high.
- Sentinel-2 gives free 10 metre red and near-infrared bands every few days, and STAC catalogues let you search them with a few lines of Python.
- Load only the bands and the area you need; tile-level cloud cover is only a rough first filter.
- Always convert stored numbers to reflectance and mask clouds, shadows and snow with the scene classification layer.
- Change maps and monthly median series turn single pictures into evidence of how land is changing.
- NDVI is the foundation for AI work such as land-cover classification and segmentation.

## Wrapping Up

You have now done what every remote-sensing engineer does in their first week: asked a question about a place, found the right images, cleaned them, and turned light into a number you can reason about. Swap in a rectangle you know well, such as your family's winter camp, a farm or a city park, and run the steps again. Ask yourself whether the map agrees with what you see on the ground. When it does not, you will learn the most. Look from far away first, then come closer.

For deeper reading, the official documentation for [pystac-client](https://pystac-client.readthedocs.io/en/stable/) and [odc-stac](https://odc-stac.readthedocs.io/en/latest/), and the [Earth Search](https://element84.com/earth-search/) and [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) sites, are the best next stops. Save this guide for your next project.
