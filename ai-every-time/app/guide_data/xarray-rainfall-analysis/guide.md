## Introduction: Ask the Data Where It Has Been

**Gridded rainfall data** is a table of numbers laid over a map: one rainfall value for every small square of land, for every day, pentad or month, often going back more than forty years. It is the raw material behind drought bulletins, crop insurance, planting calendars and most climate features that end up in machine learning models for agriculture. It is also very easy to misuse, because a neat grid hides how each number was made.

I work with satellite and rain-gauge data in Ouagadougou, turning it into planting advice for farmers across the Sahel. Before I trust any map, I ask three questions. Where did these numbers come from? What unit and time window does each value cover? What would a farmer's rain gauge say about the same place? This tutorial teaches you to answer those questions in code while you build a real analysis.

We will use **xarray**, the Python library for labelled multi-dimensional arrays, with **dask** for data too large to fit in memory, and the **CHIRPS** rainfall dataset. Working on a box over central Burkina Faso, you will open the data lazily over the network, cut out your region, compute monthly and seasonal totals, build a climatology and standardised anomalies, find the start of the rainy season in every pixel, check the result against a rain gauge, and export maps, CSV files and GeoTIFFs. The code was run against CHIRPS version 3.0 files in December 2026.

## Why Rainfall Analysis Goes Wrong

Most mistakes with gridded rainfall are not coding errors. The code runs, the map looks plausible and the numbers are wrong. A monthly total comes out at zero over the ocean because missing values were summed as nothing. A season looks two weeks early because the dry-spell rule was applied to a daily series that was never observed day by day. An anomaly map looks dramatic because the climatology was computed from five years instead of thirty.

The cure is a habit, not a library: know the provenance, check the units at every step and compare against something on the ground. Keep that habit in mind through every step that follows.

## Where the Numbers Come From

Rainfall is measured in two very different ways, and every gridded product is some mix of them.

### Rain Gauges

A **rain gauge** is a funnel and a measuring cylinder. It gives the most direct measurement there is, but only for a single point the size of a dinner plate. Sahelian rain falls mostly from convective storms that can drench one village and miss the next, so one gauge says little about the area around it. Gauges are also sparse across much of West Africa, records have gaps, and wind blows rain past the funnel, so gauges tend to catch less than actually fell. That last effect is called **undercatch**.

### Satellite Estimates and Blends

Satellites do not measure rain directly. Infrared sensors measure how cold cloud tops are, and very cold tops usually mean deep storm clouds that are raining. The estimate is good at saying where it rained and less good at saying how much. Blended products combine the two sources: satellite data for the spatial pattern, gauges to correct the amounts.

### CHIRPS in Brief

CHIRPS (Climate Hazards Center InfraRed Precipitation with Stations) is one of the most widely used blends for Africa, produced by the Climate Hazards Center at the University of California, Santa Barbara. Version 3.0 was released in 2025, and version 2.0 is being retired: its last month of production is December 2026. These facts come from the Climate Hazards Center's own documentation, checked in December 2026:

| Property | CHIRPS v3.0 |
| :--- | :--- |
| Coverage | Land only, 60°N to 60°S, all longitudes |
| Grid | 0.05°, roughly 5.5 km at the equator |
| Period | 1981 to near-real time |
| Time steps | Daily, pentadal, dekadal, monthly, multi-month and annual |
| Formats | NetCDF, GeoTIFF and others |
| Versions | Preliminary (two days after each pentad ends), then final (usually complete in the third week of the following month) |
| Missing data | Filled with ERA5 reanalysis |

Two details matter a lot for the work below. First, CHIRPS is built at pentadal and monthly time steps. The **daily** files are made by splitting each pentad total across its five or six days, using the day-to-day timing from either the ERA5 reanalysis (the `rnl` files, from 1981) or the IMERG satellite product (the `sat` files, from 1998). The Climate Hazards Center warns that onset dates, dry spells and wet-day counts can differ between the two, and recommends pentadal or monthly totals wherever the science allows. Second, version 3.0 corrects station data for undercatch, so it is wetter overall than version 2.0. Never mix the two versions in one time series.

Always record the version, the time step and, for daily data, `rnl` or `sat`. Six months from now, someone will ask why your numbers differ from a colleague's, and the answer will be in those three facts. The data and its README are at [data.chc.ucsb.edu/products/CHIRPS/v3.0](https://data.chc.ucsb.edu/products/CHIRPS/v3.0/), and the landing page is [chc.ucsb.edu/data/chirps3](https://chc.ucsb.edu/data/chirps3).

## NetCDF and Labelled Arrays

CHIRPS comes as **NetCDF** files. A NetCDF file holds arrays plus the coordinates and metadata that say what each axis means. A CHIRPS file holds one variable, `precip`, with three dimensions: `time`, `latitude` and `longitude`. The attributes record the units (`mm/day` in the daily files, `mm/month` in the monthly ones) and the fill value used for ocean cells.

In plain NumPy you would write `rain[152, 300, 410]` and hope you remembered which axis is which. In xarray you write `rain.sel(time="2024-06-01", latitude=12.37, longitude=-1.52, method="nearest")`. The labels travel with the data through every calculation, so a mean over `time` always means a mean over time. That is the whole reason to use xarray for climate data.

## What You Need Before You Start

You need Python 3.12 or newer (recent xarray releases require it) and a little free disk space: the regional files for the box in this guide come to well under 1 GB. Install the libraries:

```bash
pip install "xarray[io]" dask aiohttp requests rioxarray matplotlib cartopy pandas
```

The `io` extra brings the NetCDF readers (netCDF4 and h5netcdf) and `fsspec`. Together with `aiohttp` and `requests`, they let xarray read remote NetCDF files over HTTP, downloading only the pieces you ask for. `rioxarray` writes GeoTIFFs, and `cartopy` draws coastlines and borders on maps.

## Step One: Open a Dataset Lazily

A year of global daily CHIRPS v3.0 at 0.05° is a single NetCDF file of about 3.9 GB on the server, and the uncompressed array is around 25 GB. You do not want all of it. **Lazy loading** means xarray reads only the metadata when you open a file and fetches actual numbers only when you compute something.

### Reading Only Your Box Over the Network

The files are stored in compressed chunks, so xarray can fetch just the chunks that overlap your region:

```python
import fsspec
import xarray as xr

BASE = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0"

def open_remote(url):
    """Open a remote NetCDF file lazily; nothing is downloaded until you compute."""
    f = fsspec.open(url, mode="rb", block_size=4 * 2**20).open()
    return xr.open_dataset(f, engine="h5netcdf", chunks={})

ds = open_remote(f"{BASE}/daily/final/rnl/netcdf/byYear/chirps-v3.0.rnl.2025.days_p05.nc")
print(ds)
print(ds["precip"].attrs["units"])
```

The printout shows 365 days, 2,400 latitudes and 7,200 longitudes, a `precip` variable backed by a dask array, and units of `mm/day`. Opening it took a few seconds because only the header was read. `chunks={}` tells xarray to use the file's own chunking for dask. Check the file names in the server listing before you run this, as folder layouts can change between releases.

### Saving a Small Local Copy

Our box covers 10°N to 14°N and 4°W to 0°, which includes Ouagadougou. Cut it out of each year and save a small local file, so the slow network step happens once:

```python
from pathlib import Path

BOX = dict(latitude=slice(10, 14), longitude=slice(-4, 0))
Path("data").mkdir(exist_ok=True)

for year in range(2023, 2026):
    url = f"{BASE}/daily/final/rnl/netcdf/byYear/chirps-v3.0.rnl.{year}.days_p05.nc"
    open_remote(url).sel(**BOX).load().to_netcdf(f"data/daily_{year}.nc")

for year in range(1991, 2026):
    url = f"{BASE}/monthly/global/netcdf/by_year/chirps-v3.0.{year}.monthly.nc"
    open_remote(url).sel(**BOX).load().to_netcdf(f"data/monthly_{year}.nc")
```

Each regional daily year is about 9 MB uncompressed. The monthly files give us 35 years for the climatology cheaply. For a long daily record across many years, plan an overnight run or download the files once and subset them from disk.

## Step Two: Select a Region and a Time Window

Now open the local files together. `open_mfdataset` stitches them along time. Then rechunk so each pixel's full time series sits in one chunk, which the onset calculation in Step Five needs:

```python
daily = xr.open_mfdataset("data/daily_*.nc", combine="by_coords")
rain = daily["precip"].chunk({"time": -1, "latitude": 40, "longitude": 40})

monthly = xr.open_mfdataset("data/monthly_*.nc", combine="by_coords")["precip"]

# One pixel: the grid cell nearest Ouagadougou
oua = rain.sel(latitude=12.37, longitude=-1.52, method="nearest")

# A time window: the 2024 rainy season
season_2024 = rain.sel(time=slice("2024-06-01", "2024-09-30"))
```

`method="nearest"` returns the closest cell centre. On a 0.05° grid that is always within about 4 km, but it is still a 5 km square, not your exact point.

### When Latitude Runs the Other Way

CHIRPS v3.0 stores latitude from south to north, so `slice(10, 14)` works. Many other datasets, including ERA5 downloads, store it north to south, and there `slice(10, 14)` silently returns an empty array. No error, just zero rows. Write the slice so it works either way:

```python
def lat_slice(da, south, north):
    """A latitude slice that works whichever way the axis runs."""
    lat = da["latitude"]
    return slice(south, north) if lat[0] < lat[-1] else slice(north, south)

core = rain.sel(latitude=lat_slice(rain, 11, 13), longitude=slice(-3, -1))
assert core.sizes["latitude"] > 0, "empty selection: check the latitude order"
```

Longitude has a similar trap: some datasets run from 0 to 360 instead of -180 to 180, so 1.52°W is 358.48. Print the first and last coordinate values whenever you open a new dataset.

## Step Three: Monthly and Seasonal Totals

Daily rain becomes useful when you add it up. `resample` groups along time by calendar period:

```python
monthly_from_daily = rain.resample(time="MS").sum(min_count=1)
monthly_from_daily.attrs["units"] = "mm/month"

jjas_days = rain.where(rain["time"].dt.month.isin([6, 7, 8, 9]), drop=True)
jjas_total = jjas_days.resample(time="YS").sum(min_count=1)
jjas_total.attrs["units"] = "mm/season"
```

`"MS"` means month start and `"YS"` means year start. June to September (JJAS) is the main rainy season across most of the Sahel. For the pixel nearest Ouagadougou, 2024 gave 102 mm in May, 57 in June, 238 in July, 233 in August, 213 in September and 64 in October: a JJAS total of 741 mm. xarray's built-in `time.season` only knows the three-month seasons DJF, MAM, JJA and SON, so for JJAS select the months yourself, as above. Recent xarray releases also offer `xarray.groupers.SeasonResampler` for custom seasons, for example `rain.resample(time=SeasonResampler(["JJAS"])).sum(min_count=1)`, but the explicit month filter is easier to read and check. Notice that the code sets the `units` attribute each time. xarray keeps the old `mm/day` attribute after a sum, which is now wrong.

### The min_count Trap

By default, xarray skips missing values when it sums, so a cell where every value is missing sums to **zero**, not to missing. Over the ocean or outside the data, that turns "no data" into "no rain":

```python
import numpy as np

x = xr.DataArray([np.nan, np.nan])
print(float(x.sum()))             # 0.0  -- looks like a drought
print(float(x.sum(min_count=1)))  # nan  -- correctly missing
```

Always pass `min_count=1` (or a stricter number, such as the days in the period) when you sum rainfall.

## Step Four: Climatology and Standardised Anomalies

A rainfall total means little on its own. In CHIRPS v3.0, the average June to September total for 1991 to 2020 is about 505 mm at Dori in the north of Burkina Faso and about 830 mm at Bobo-Dioulasso in the south-west, so 600 mm is a wet season in Dori and a dry one in Bobo-Dioulasso. You need a **climatology**, the long-term average for each place and time of year, and the **anomaly**, how far one season sits from it. The World Meteorological Organization's current standard reference period is 1991 to 2020, and we have the monthly files to match:

```python
seasonal = (monthly.where(monthly["time"].dt.month.isin([6, 7, 8, 9]), drop=True)
                   .resample(time="YS").sum(min_count=4))
seasonal.attrs["units"] = "mm/season"

base = seasonal.sel(time=slice("1991", "2020"))
clim_mean = base.mean("time")
clim_std = base.std("time")

anomaly_mm = seasonal - clim_mean               # mm above or below normal
anomaly_pct = 100 * anomaly_mm / clim_mean      # percent of normal
z = anomaly_mm / clim_std                        # standardised anomaly

z_2024 = z.sel(time="2024").squeeze()
print(float(z_2024.mean()))
```

A **standardised anomaly** divides by the year-to-year standard deviation, so a value of +1 means "one typical year's swing wetter than normal" wherever you are. That makes dry Dori and wet Bobo-Dioulasso comparable on one map. Here `min_count=4` makes a season with any missing month come out as missing.

For monthly anomalies, group by calendar month so each month is compared with its own normal:

```python
monthly_clim = monthly.sel(time=slice("1991", "2020")).groupby("time.month").mean()
monthly_anom = monthly.groupby("time.month") - monthly_clim
```

Rainfall totals are skewed, especially in dry places and short periods, so a standardised anomaly is a quick screen, not a drought index. For formal drought monitoring, use the Standardized Precipitation Index (SPI), which fits a probability distribution to the totals first.

## Step Five: Find the Rainy-Season Onset in Every Pixel

For a farmer, the start of the rains matters more than the season total. Sowing after a false start, a good storm followed by two dry weeks, can mean replanting with seed the household cannot spare. An **onset rule** captures this: enough rain to sow, then no long dry spell that would kill the seedlings.

### Onset Rules Used in West Africa

| Rule | Wet condition | Dry-spell check | Search starts |
| :--- | :--- | :--- | :--- |
| Sivakumar (1988) | At least 20 mm in 3 consecutive days | No dry spell longer than 7 days in the next 30 days | 1 May |
| Dodd and Jolliffe (2001) | At least 25 mm in 5 consecutive days | No dry spell of 7 days or more in the next 30 days | Varies by study and zone |
| Simple threshold | At least 20 mm in 3 consecutive days | None | 1 May |

Studies define a dry day differently, often as less than 1 mm or 0.85 mm, so state your threshold. The simple threshold rule is useful as a comparison because it shows how many onsets are false starts. We will code the Sivakumar rule.

### Coding the Rule

Write the rule for one pixel's daily series as plain NumPy, then let `xr.apply_ufunc` run it on every pixel:

```python
def onset_day(rain_mm, doy, eligible, wet_mm=20.0, window=3,
              dry_mm=1.0, max_dry=7, check=30):
    """Day of year of the first onset that passes the dry-spell check, or NaN."""
    if np.all(np.isnan(rain_mm)):
        return np.nan                       # ocean or no data
    r = np.nan_to_num(rain_mm)
    for i in range(r.size - window - check + 1):
        if not eligible[i] or r[i:i + window].sum() < wet_mm:
            continue
        dry = r[i + window:i + window + check] < dry_mm
        run = longest = 0
        for d in dry:
            run = run + 1 if d else 0
            longest = max(longest, run)
        if longest <= max_dry:
            return float(doy[i])
    return np.nan                           # no valid onset this year

def onset_for_year(year_rain):
    t = year_rain["time"]
    return xr.apply_ufunc(
        onset_day, year_rain, t.dt.dayofyear, t.dt.month >= 5,
        input_core_dims=[["time"], ["time"], ["time"]],
        vectorize=True, dask="parallelized", output_dtypes=[float],
    )

onset = rain.groupby("time.year").map(onset_for_year).compute()
onset.attrs = {"units": "day of year", "rule": "Sivakumar 1988, CHIRPS v3.0 rnl"}
print(onset.mean(["latitude", "longitude"]).values)
```

A few choices here are deliberate. The eligibility test uses `month >= 5` rather than day 121, because day 121 is 30 April in a leap year. The function returns `NaN` when no onset is found, rather than a made-up date. And the attributes record the rule and the data, so the file explains itself.

Take the pixel nearest Ouagadougou in 2024. Plot its daily rain and cumulative rain from 1 May, and the rule is easy to follow: 25.7 mm fell on 6 to 8 May, and the longest run of dry days in the next 30 days was 6 days, so the onset is 6 May. A dry spell of 8 days in that window would have pushed the search on to the next wet spell.

On our box, the mean onset across all pixels came out between late May and mid-June in each of 2023, 2024 and 2025. The spread inside the box was far larger than the spread between years: in 2024, pixels on the southern edge (10°N to 11°N) averaged around 9 May, while those on the northern edge (13°N to 14°N) averaged late June. That is about 330 km and six to seven weeks apart, which is why one planting date for a whole country is bad advice. A few pixels returned 1 May, the very first day the rule may choose. That usually means the rains had started before the search window opened, so treat those pixels as "on or before 1 May" and consider an earlier start date for wetter zones.

Because the daily timing comes from ERA5 or IMERG, rerun the rule on the `sat` files as a sensitivity test. If the onset maps differ by more than a pentad, say so in your results.

## Step Six: Check Against a Rain Gauge

Your onset map is a model of reality. Before anyone acts on it, compare it with a gauge. Suppose you have daily readings from a station as a CSV file with `date` and `rain_mm` columns:

```python
import pandas as pd

gauge = (pd.read_csv("gauge_ouagadougou.csv", parse_dates=["date"])
           .set_index("date")["rain_mm"])

pixel = oua.to_series()
both = pd.concat({"gauge": gauge, "chirps": pixel}, axis=1).dropna()

# Compare pentad-like 5-day totals, not single days
five_day = both.resample("5D").sum(min_count=5).dropna()
bias = (five_day["chirps"] - five_day["gauge"]).mean()
rmse = ((five_day["chirps"] - five_day["gauge"]) ** 2).mean() ** 0.5
corr = five_day["chirps"].corr(five_day["gauge"])
print(f"5-day totals: bias {bias:.1f} mm, RMSE {rmse:.1f} mm, correlation {corr:.2f}")
```

Read the numbers with provenance in mind:

- **Point versus area.** A gauge is a point and a pixel is a 5 km square average. Expect the gauge to show bigger extremes and more dry days.
- **Not independent.** If your station reports internationally, CHIRPS may already include it. The CHIRPS diagnostics folder has a list of the stations used (`diagnostics/list_of_stations_used`), so check before you call a good match "validation".
- **Undercatch.** CHIRPS v3.0 uses undercatch-corrected station data, and the Climate Hazards Center recommends comparing it against corrected gauge data. A raw gauge will usually read a little lower.
- **Day boundaries.** CHIRPS daily dates are UTC calendar days, while many gauges are read at a fixed local morning hour. Compare 5-day or monthly totals to reduce the effect.

Then run the same onset rule on the gauge series and compare the dates year by year. That is the comparison a farmer cares about:

```python
full = gauge.reindex(pd.date_range(gauge.index.min(), gauge.index.max(), freq="D"))
print(f"{int(full.isna().sum())} missing gauge days")   # onset_day counts these as dry

for year, g in full.groupby(full.index.year):
    gauge_doy = onset_day(g.to_numpy(), g.index.dayofyear.to_numpy(), g.index.month.to_numpy() >= 5)
    chirps_doy = onset.sel(year=year, latitude=12.37, longitude=-1.52, method="nearest").item()
    print(year, "gauge:", gauge_doy, "CHIRPS:", chirps_doy)
```

`reindex` makes the gaps visible. A gauge record with many missing days in May or June cannot test an onset date, so report those years as missing rather than as a disagreement.

## Step Seven: Maps and Exports

### Maps with Cartopy

A map with borders tells a reader where they are. Brown for dry and green for wet is the convention for rainfall anomalies:

```python
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                         subplot_kw={"projection": ccrs.PlateCarree()})

onset.sel(year=2024).plot(ax=axes[0], cmap="viridis_r",
                          cbar_kwargs={"label": "Onset (day of year)"})
z_2024.plot(ax=axes[1], cmap="BrBG", vmin=-2, vmax=2,
            cbar_kwargs={"label": "JJAS standardised anomaly"})

for ax, title in zip(axes, ["Rainy-season onset, 2024", "JJAS rainfall anomaly, 2024"]):
    ax.add_feature(cfeature.BORDERS, linewidth=0.8)
    ax.set_title(title)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3)
    gl.top_labels = gl.right_labels = False

fig.text(0.5, 0.01, "Data: CHIRPS v3.0 (Climate Hazards Center). Base period 1991-2020.",
         ha="center", fontsize=8)
fig.savefig("onset_anomaly_2024.png", dpi=200, bbox_inches="tight")
```

`BrBG` runs from brown to blue-green, and fixing `vmin` and `vmax` at -2 and +2 keeps zero in the middle, so colours mean the same thing on every map you make. Cartopy downloads the border shapes the first time you use them.

Look hard at the first map before you share it. On our box, the 2024 onset map shows blocky patches about 25 km across. Those blocks are the 0.25° ERA5 grid that supplied the day-to-day timing, showing through the 0.05° CHIRPS grid. The anomaly map, built from monthly totals, has no such blocks. That is provenance you can see with your own eyes, and a good reason to report onset for districts or zones rather than single pixels.

### CSV and GeoTIFF

People without Python need tables and GIS layers:

```python
import rioxarray  # noqa: F401  (adds the .rio accessor)

# A tidy table: one row per pixel and year
table = onset.to_dataframe(name="onset_doy").reset_index()
table.to_csv("onset_by_pixel.csv", index=False)

# A GeoTIFF that opens in QGIS
layer = (z_2024.drop_vars("time", errors="ignore")
               .rio.set_spatial_dims(x_dim="longitude", y_dim="latitude")
               .rio.write_crs("EPSG:4326"))
layer.rio.to_raster("jjas_anomaly_2024.tif")
```

For a district summary instead of pixels, average with the right weights, as explained under Common Mistakes.

## Using the Results as Machine Learning Features

Onset dates, seasonal totals and anomalies make strong features for yield prediction, food-security early warning and crop insurance models. Build one table per pixel and year:

```python
features = xr.Dataset({
    "onset_doy": onset,
    "jjas_mm": seasonal.groupby("time.year").first(),
    "jjas_z": z.groupby("time.year").first(),
}).sel(year=slice(2023, 2025))

df = features.to_dataframe().reset_index().dropna()
print(df.head())
```

Three rules keep these features honest:

1. **Compute the climatology from training years only.** If your test years helped set the mean and standard deviation, the anomaly leaks future information into training.
2. **Split by year, not by row.** Neighbouring pixels in the same season are nearly copies of each other. A random split puts near-duplicates on both sides and makes the model look far better than it is.
3. **Match the timing to the decision.** A model that advises on sowing cannot use the season total, which is known only in October. Use only what is available at the time the prediction is made.

## Common Mistakes

-> **Mistake 1: Summing without min_count.** Ocean cells and gaps become 0 mm. Pass `min_count=1` or stricter to every rainfall sum.
-> **Mistake 2: Trusting stale units.** After `resample().sum()`, the attribute still says `mm/day`. Set `units` after every aggregation, and check that daily and monthly files agree on totals.
-> **Mistake 3: Empty selections from latitude order.** A slice in the wrong direction returns nothing, silently. Use a helper like `lat_slice` and assert the size.
-> **Mistake 4: Mixing calendars.** CHIRPS uses the standard calendar, but climate model output often uses `noleap` or `360_day` calendars, which xarray opens as `cftime` dates. Convert with `convert_calendar` before combining, and never assume day 121 is the same date every year.
-> **Mistake 5: Unweighted area averages.** A degree of longitude shrinks towards the poles, so grid cells further from the equator cover less ground. Weight by the cosine of latitude: `rain.weighted(np.cos(np.deg2rad(rain.latitude))).mean(["latitude", "longitude"])`. Over a small Sahel box the effect is small, but over a continent it matters.
-> **Mistake 6: Chunks that are too small or too big.** Thousands of tiny chunks make dask slow, and one giant chunk fills memory. Aim for chunks of tens to a few hundred megabytes, with a single chunk along `time` before `apply_ufunc`.
-> **Mistake 7: Treating daily CHIRPS as observed daily rain.** Daily values are pentad totals split by ERA5 or IMERG timing. Prefer pentads for dry spells and onset where you can, and compare `rnl` with `sat` where you cannot.
-> **Mistake 8: Mixing versions.** Version 3.0 is wetter than version 2.0. Never join a v2.0 history to v3.0 recent data in one series.

## Action Checklist

- [ ] Record the dataset, version, time step and, for daily data, `rnl` or `sat`.
- [ ] Print the first and last latitude and longitude values of every new dataset.
- [ ] Assert that every regional selection is not empty.
- [ ] Use `min_count` in every rainfall sum and reset `units` afterwards.
- [ ] Build the climatology from a full 30-year base period, such as 1991 to 2020.
- [ ] State your onset rule and dry-day threshold in the file attributes and the figure caption.
- [ ] Rerun the onset rule on a second daily product and report the difference.
- [ ] Compare 5-day or monthly totals and onset dates against at least one gauge.
- [ ] Weight area averages by the cosine of latitude.
- [ ] For machine learning, compute anomalies from training years only and split by year.

## Key Takeaways

- Gridded rainfall is a blend of gauges and satellites; knowing which version and time step you have is part of the analysis.
- xarray keeps labels on your data, and dask with lazy loading lets you pull a small region out of files far larger than memory.
- Seasonal totals need `min_count` and fresh units; anomalies need a proper base period and are best standardised for comparison across places.
- An onset rule is easy to code per pixel with `apply_ufunc`, but daily CHIRPS timing is borrowed from other products, so always test sensitivity.
- A gauge comparison is not optional: it is how you learn what your map can and cannot say.

## Wrapping Up

You now have a full pipeline from remote NetCDF files to onset maps, anomaly maps, CSV tables and GeoTIFFs, with the checks that keep it honest. Next, try the same steps on pentadal data to see how much the onset dates move, add the end of the season to estimate its length, or feed the features into a simple yield model with a year-based split. Whatever you build, keep asking the data where it has been before you let it speak to a farmer.
