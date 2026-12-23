import datetime as dt
import io
import os
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates
import tempfile
from sunpy.coordinates import sun
from pathlib import Path

import hvpy
from hvpy.datasource import DataSource
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import requests
from astropy.io import fits
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
import streamlit as st
import astropy.units as u
from astropy.coordinates import SkyCoord
from sunpy.map import Map
from sunpy.coordinates import SphericalScreen
from reproject import reproject_interp

SOURCES = {
    'LASCO C3': (DataSource.LASCO_C3.value, 'gray', 2.4),
    'LASCO C2': (DataSource.LASCO_C2.value, 'gray', 2.2),
    'AIA 171': (DataSource.AIA_171.value, 'Blues_r', 1.0),
    'AIA 193': (DataSource.AIA_193.value, 'gray', 1.0),
    'AIA 304': (DataSource.AIA_304.value, 'gray', 1.0),
    'HMI Magnetogram': (19, 'gray', 1.0),
}

@st.cache_data(show_spinner=False, max_entries=64)
def download_image(name, time):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'image.jp2'
        hvpy.save_file(hvpy.getJP2Image(time, SOURCES[name][0]),
                       filename=str(path), overwrite=True)
        return path.read_bytes()


def load_map(name, time):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'image.jp2'
        path.write_bytes(download_image(name, time))
        return Map(str(path))


def load_radio(file):
    radio = pd.read_csv(file)
    radio.columns = radio.columns.str.strip()
    columns = ['frequency MHz', 'Radius arcsec', 'x pos', 'y pos']
    for column in columns:
        radio[column] = pd.to_numeric(radio[column], errors='coerce')
    good = np.isfinite(radio[columns]).all(axis=1)
    good &= (radio[columns[0]] > 0) & (radio[columns[1]] > 0)
    if 'time_utc' in radio:
        radio['time_utc'] = pd.to_datetime(radio['time_utc'], utc=True, errors='coerce')
        good &= radio['time_utc'].notna()
    return radio.loc[good].copy(), int((~good).sum())


def make_plot(time, names, radio, opacity, boundaries, limit, freq_range, tolerance, show_radio, fieldlines=None):
    maps = {name: load_map(name, time) for name in names}
    reference = maps[names[0]]
    requested = pd.Timestamp(time, tz='UTC')
    dates = {name: m.date.isot for name, m in maps.items()}
    for name, m in maps.items():
        age = abs((pd.to_datetime(m.date.utc.datetime, utc=True) - requested).total_seconds()) / 60
        if age > tolerance:
            raise ValueError(f'{name}: archive image is {age:.1f} minutes from requested time.')
    fig = plt.figure(figsize=(9, 8), facecolor='white')
    ax = fig.add_subplot(111, projection=reference)
    ax.set_facecolor('white')
    try:
        for name, m in maps.items():
            _, color, power = SOURCES[name]
            with SphericalScreen(m.observer_coordinate, only_off_disk=True):
                data, footprint = reproject_interp(m, reference.wcs, shape_out=reference.data.shape)
            good = (footprint > 0.5) & np.isfinite(data)
            if not good.any():
                raise ValueError(f'No valid pixels for {name}')
            low, high = np.percentile(data[good], [3, 99.7])
            if high <= low:
                raise ValueError(f'No image contrast for {name}')
            picture = np.clip((data-low)/(high-low), 0, 1)**power
            picture[~good] = np.nan
            cmap = plt.get_cmap(color).copy()
            cmap.set_bad((0, 0, 0, 0))
            ax.imshow(picture, origin='lower', cmap=cmap, vmin=0, vmax=1)
        rsun = reference.rsun_obs.to_value(u.arcsec)
        scale = abs(reference.scale.axis1.to_value(u.arcsec/u.pix))
        norm = LogNorm(vmin=freq_range[0], vmax=max(freq_range[1], freq_range[0]*1.00001))
        cmap = plt.get_cmap('turbo')
        if not show_radio:
            radio = radio.iloc[:0]
        coords = SkyCoord(radio['x pos'].to_numpy()*u.arcsec,
                          radio['y pos'].to_numpy()*u.arcsec, frame=reference.coordinate_frame)
        px, py = reference.world_to_pixel(coords)
        count = 0
        plotted = []
        for i, (_, row) in enumerate(radio.iterrows()):
            if (np.isfinite(px.value[i]) and np.isfinite(py.value[i])
                    and abs(row['x pos']) <= limit + row['Radius arcsec']
                    and abs(row['y pos']) <= limit + row['Radius arcsec']):
                ax.add_patch(Circle((px.value[i], py.value[i]), row['Radius arcsec']/scale,
                                    fill=False, edgecolor=cmap(norm(row['frequency MHz'])),
                                    linewidth=0.8, alpha=opacity))
                count += 1
                point = {'CSV row': int(row.name)+2, 'frequency MHz': float(row['frequency MHz']),
                         'x pos': float(row['x pos']), 'y pos': float(row['y pos']),
                         'Radius arcsec': float(row['Radius arcsec']),
                         'Projected distance Rsun': float(np.hypot(row['x pos'], row['y pos'])/rsun)}
                if 'time_utc' in row:
                    point['time_utc'] = str(row['time_utc'])
                plotted.append((point, px.value[i], py.value[i], row['Radius arcsec']/scale))
        if fieldlines:
            for coords, is_open in fieldlines:
                hp = coords.transform_to(reference.coordinate_frame)
                visible = hp.frame.is_visible()
                xx, yy = reference.world_to_pixel(hp)
                ax.plot(np.where(visible, xx.value, np.nan), np.where(visible, yy.value, np.nan),
                        color='cyan' if is_open else 'orange', linewidth=.7, alpha=.85)
        if boundaries and limit >= 15*rsun:
            theta = np.linspace(0, 2*np.pi, 500)
            for radius, color in [(15, 'teal'), (23, 'green')]:
                if radius*rsun > limit:
                    continue
                coords = SkyCoord(radius*rsun*np.cos(theta)*u.arcsec,
                                  radius*rsun*np.sin(theta)*u.arcsec, frame=reference.coordinate_frame)
                x, y = reference.world_to_pixel(coords)
                ax.plot(x.value, y.value, '--', color=color, label=f'{radius} R☉')
            ax.legend(loc='upper right')
        corners = SkyCoord(np.array([-limit, limit])*u.arcsec,
                           np.array([-limit, limit])*u.arcsec, frame=reference.coordinate_frame)
        x, y = reference.world_to_pixel(corners)
        ax.set_xlim(*sorted(x.value))
        ax.set_ylim(*sorted(y.value))
        ax.set_aspect('equal')
        ax.coords.grid(color='black', alpha=.15, linestyle=':')
        for coord in ax.coords:
            coord.set_ticklabel(color='black')
        ax.set_title('Solar close-up — '+time.strftime('%Y-%m-%d %H:%M UTC')+
                     '\n'+', '.join(names), color='black')
        if show_radio:
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=.06)
            bar.set_label('Radio frequency (MHz)', color='black'); bar.ax.tick_params(colors='black')
        fig.canvas.draw()
        width, height = fig.bbox.width, fig.bbox.height
        points = []
        for point, cx, cy, radius in plotted:
            x0, y0 = ax.transData.transform((cx, cy))
            x1, _ = ax.transData.transform((cx+radius, cy))
            point.update(cx=float(x0/width), cy=float(1-y0/height), rx=float(abs(x1-x0)/width))
            points.append(point)
        box = ax.get_window_extent()
        bounds = (box.x0/width, 1-box.y1/height, box.x1/width, 1-box.y0/height)
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=120, facecolor='white')
        return buffer.getvalue(), dates, count, points, bounds
    finally:
        plt.close(fig)



OVRO_ARCHIVE = 'https://ovro-lwa-solar.s3.us-west-2.amazonaws.com/spec_fits'


@st.cache_data(show_spinner=False, max_entries=6, ttl=3600)
def load_ovro_day(day, start, end):
    url = f'{OVRO_ARCHIVE}/{day.year}/{day:%Y%m%d}.fits'
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'spectrum.fits'
        with requests.get(url, stream=True, timeout=(15, 90)) as response:
            if response.status_code == 404:
                return None, None
            response.raise_for_status()
            with path.open('wb') as f:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    f.write(chunk)
        with fits.open(path, memmap=True) as h:
            table = h['SFREQ']
            name = next((n for n in table.columns.names
                         if n.lower() in ('fghz', 'sfreq', 'freq', 'frequency')), None)
            if name is None and len(table.columns.names) == 1:
                name = table.columns.names[0]
            if name is None:
                raise ValueError('Frequency column not recognized.')
            unit = u.Unit(table.columns[name].unit or 'GHz')
            frequencies = (np.ravel(table.data[name]).astype(float)*unit).to_value(u.MHz)
            mjd = np.ravel(h['UT'].data['mjd']).astype(float)
            milliseconds = np.ravel(h['UT'].data['time']).astype(float)
            times = (pd.to_datetime(mjd, unit='D', origin='1858-11-17')
                     + pd.to_timedelta(milliseconds, unit='ms')).to_numpy(dtype='datetime64[ns]')
            indices = np.flatnonzero((times >= np.datetime64(start)) &
                                     (times <= np.datetime64(end)))
            if len(indices) == 0:
                return None, url
            step = max(1, int(np.ceil(len(indices)/1200)))
            i = slice(indices[0], indices[-1]+1, step)
            shape = h[0].shape
            if shape[-2:] == (len(frequencies), len(times)):
                flux = h[0].section[(0,)*(len(shape)-2) + (slice(None), i)]
            elif shape[-2:] == (len(times), len(frequencies)):
                flux = h[0].section[(0,)*(len(shape)-2) + (i, slice(None))].T
            else:
                raise ValueError('Spectrum dimensions do not match the time and frequency tables.')
            flux = np.array(flux, dtype=np.float32)
            selected_times = times[i]
            valid = (selected_times >= np.datetime64(start)) & (selected_times <= np.datetime64(end))
            order = np.argsort(frequencies)
            return (day.isoformat(), selected_times[valid], frequencies[order],
                    flux[order][:, valid]), url


def load_ovro(start, end):
    data, links, notes = [], {}, []
    day = start.date()
    while day <= end.date():
        try:
            spectrum, url = load_ovro_day(day, start, end)
            if url:
                links[day.isoformat()] = url
            if spectrum is not None:
                data.append(spectrum)
            else:
                notes.append(f'{day}: no archived observations in the selected UTC interval.')
        except Exception as error:
            notes.append(f'{day}: OVRO retrieval failed: {error}')
        day += dt.timedelta(days=1)
    return data, links, notes


def spectrum_limits(data):
    values = []
    for _, _, _, flux in data:
        sample = flux[::4, ::4]
        values.extend(sample[np.isfinite(sample) & (sample > 0)])
    if not values:
        return 1., 10.
    low, high = np.percentile(values, [5, 99])
    return float(low), max(float(high), float(low)*1.00001)


def make_spectrum(data, start, end, when, limits):
    fig, ax = plt.subplots(figsize=(9, 8), facecolor='white')
    norm = LogNorm(*limits)
    for _, times, frequencies, flux in data:
        x = mdates.date2num(times)
        if len(x) < 2:
            continue
        gaps = np.where(np.diff(x) > max(np.median(np.diff(x))*5, 60/86400))[0]+1
        for group in np.split(np.arange(len(x)), gaps):
            if len(group) < 2:
                continue
            ax.pcolormesh(x[group], frequencies, np.ma.masked_less_equal(flux[:, group], 0),
                          cmap='viridis', shading='nearest', norm=norm, rasterized=True)
    ax.axvline(mdates.date2num(when), color='red', linestyle='--', linewidth=1.5,
               label='Solar overlay time')
    ax.set_xlim(mdates.date2num(start), mdates.date2num(end))
    if data:
        ax.set_ylim(min(f.min() for _, _, f, _ in data), max(f.max() for _, _, f, _ in data))
    else:
        ax.set_ylim(13.4, 86.9)
        ax.text(.5, .5, 'No OVRO observations in this interval',
                transform=ax.transAxes, ha='center')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M', tz=dt.timezone.utc))
    ax.set_xlabel('Time (UTC)')
    ax.set_ylabel('Frequency (MHz)')
    ax.set_title('OVRO-LWA dynamic spectrum\n'+when.strftime('%Y-%m-%d %H:%M UTC'))
    ax.legend(loc='upper right')
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax,
                 label='Stokes I flux density (Jy)')
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=120, facecolor='white')
    plt.close(fig)
    return buffer.getvalue()


def spectrum_data(data):
    arrays = {}
    for day, times, frequencies, flux in data:
        key = day.replace('-', '')
        arrays[f'time_utc_{key}'] = times.astype(str)
        arrays[f'frequency_mhz_{key}'] = frequencies
        arrays[f'stokes_i_jy_{key}'] = flux
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def make_movie(images, fps, spectra=None):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'movie.mp4'
        with imageio.get_writer(str(path), fps=fps, codec='libx264') as writer:
            for i, png in enumerate(images):
                frame = imageio.imread(io.BytesIO(png))[:, :, :3]
                if spectra is not None:
                    other = imageio.imread(io.BytesIO(spectra[i]))[:, :, :3]
                    frame = np.concatenate([frame, other], axis=1)
                writer.append_data(frame)
        return path.read_bytes()


EVENT_COLUMNS = ['Catalog', 'Event', 'Start UTC', 'End UTC', 'Window', 'Details']


def event_row(catalog, name, start, end=None, details=''):
    start = pd.to_datetime(start, utc=True, errors='coerce')
    if pd.isna(start):
        return None
    end = pd.to_datetime(end, utc=True, errors='coerce')
    if pd.isna(end) or end <= start:
        end = start + pd.Timedelta(hours=2)
        window = 'Suggested: 2 hours after event time'
    else:
        window = 'Catalog start and end'
    return dict(zip(EVENT_COLUMNS, [catalog, name, start, end, window, details]))


@st.cache_data(ttl=3600, show_spinner=False, max_entries=20)
def search_events(catalog, first, last, event_type):
    from sunpy.net import Fido, attrs as a
    rows = []
    begin = dt.datetime.combine(first, dt.time())
    finish = dt.datetime.combine(last + dt.timedelta(days=1), dt.time())
    if catalog in ('HEK', 'GOES flare catalog'):
        code = 'FL' if catalog == 'GOES flare catalog' else event_type
        query = [a.Time(begin, finish), a.hek.EventType(code)]
        if catalog == 'GOES flare catalog':
            query.append(a.hek.OBS.Observatory == 'GOES')
        result = Fido.search(*query)
        if len(result):
            for row in result['hek']:
                columns = row.colnames
                def value(key):
                    return row[key] if key in columns and not np.ma.is_masked(row[key]) else None
                start = value('event_starttime')
                end = value('event_endtime')
                start = getattr(start, 'isot', start)
                end = getattr(end, 'isot', end)
                cls = value('fl_goescls')
                region = value('ar_noaanum')
                name = f'Flare {cls or ""}' if code == 'FL' else 'Active region'
                details = f'NOAA region: {region}' if region else ''
                rows.append(event_row(catalog, name.strip(), start, end, details))
    elif catalog == 'DONKI':
        endpoint = 'FLR' if event_type == 'FL' else 'CME'
        key = os.environ.get('NASA_API_KEY', 'DEMO_KEY')
        try:
            response = requests.get(f'https://api.nasa.gov/DONKI/{endpoint}',
                                    params={'startDate': str(first), 'endDate': str(last),
                                            'api_key': key}, timeout=45)
        except requests.RequestException:
            raise ValueError('Unable to reach the DONKI service.') from None
        if not response.ok:
            raise ValueError(f'DONKI returned HTTP {response.status_code}.')
        for row in response.json():
            if endpoint == 'FLR':
                rows.append(event_row(catalog, f'Flare {row.get("classType", "")}',
                                      row.get('beginTime'), row.get('endTime'),
                                      f'NOAA region: {row.get("activeRegionNum", "")}'))
            else:
                analyses = row.get('cmeAnalyses') or []
                best = next((x for x in analyses if x.get('isMostAccurate')), {})
                details = f'Speed: {best.get("speed", "unknown")} km/s; Half-angle: {best.get("halfAngle", "unknown")}°'
                rows.append(event_row(catalog, 'CME', row.get('startTime'), None, details))
    elif catalog == 'CDAW CME catalog':
        for month in pd.period_range(first, last, freq='M'):
            stamp = month.strftime('%Y_%m')
            url = f'https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL_ver2/{stamp}/univ{stamp}.html'
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            for table in pd.read_html(io.StringIO(response.text)):
                if table.shape[1] < 5:
                    continue
                for values in table.itertuples(index=False, name=None):
                    start = pd.to_datetime(f'{values[0]} {values[1]}',
                                           format='%Y/%m/%d %H:%M:%S', utc=True, errors='coerce')
                    if pd.isna(start):
                        continue
                    if first <= start.date() <= last:
                        details = f'Position angle: {values[2]}; Width: {values[3]}°; Linear speed: {values[4]} km/s'
                        rows.append(event_row(catalog, 'CME first C2 appearance', start, None, details))
    events = pd.DataFrame([row for row in rows if row is not None], columns=EVENT_COLUMNS)
    if not events.empty:
        events = events.drop_duplicates().sort_values('Start UTC').reset_index(drop=True)
    return events


def use_event(row):
    start = pd.Timestamp(row['Start UTC']).tz_convert('UTC').to_pydatetime()
    end = pd.Timestamp(row['End UTC']).tz_convert('UTC').to_pydatetime()
    start = start.replace(second=0, microsecond=0)
    if end.second or end.microsecond:
        end = end.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    end = max(end, start + dt.timedelta(minutes=1))
    if end-start > dt.timedelta(hours=118):
        end = start + dt.timedelta(hours=2)
        st.session_state['event_note'] = 'The catalog event is longer than the movie limit. A two-hour window was selected.'
    else:
        st.session_state['event_note'] = 'Observation times were filled to the nearest enclosing minute. Adjust the window before generating.'
    st.session_state['obs_date'] = start.date()
    st.session_state['obs_time'] = start.time()
    st.session_state['obs_end_date'] = end.date()
    st.session_state['obs_end_time'] = end.time()
    st.session_state['output_mode'] = 'Movie'
    minutes = (end-start).total_seconds()/60
    st.session_state['movie_cadence'] = min(120, max(1, int(np.ceil(minutes/59))))
    st.session_state.pop('result', None)


def event_search():
    with st.sidebar.expander('Search solar events'):
        catalog = st.selectbox('Catalog', ['HEK', 'GOES flare catalog', 'CDAW CME catalog', 'DONKI'])
        first = st.date_input('Search from', dt.date(2024, 1, 29))
        last = st.date_input('Search through', first)
        if catalog == 'HEK':
            event_type = {'Flares': 'FL', 'Active regions': 'AR'}[st.radio('Event type', ['Flares', 'Active regions'])]
        elif catalog == 'DONKI':
            event_type = {'Flares': 'FL', 'CMEs': 'CME'}[st.radio('Event type', ['Flares', 'CMEs'])]
        else:
            event_type = 'FL' if catalog == 'GOES flare catalog' else 'CME'
        if st.button('Search catalog'):
            st.session_state.pop('events', None)
            if last < first or (last-first).days > 30:
                st.warning('Select a valid search range of 31 days or less.')
            else:
                try:
                    with st.spinner('Searching catalog...'):
                        st.session_state['events'] = search_events(catalog, first, last, event_type)
                except Exception as error:
                    st.error(f'Catalog search failed: {error}')
        events = st.session_state.get('events')
        if events is not None:
            if events.empty:
                st.info('No matching events.')
            else:
                labels = [f"{row['Catalog']} | {row['Start UTC']:%m-%d %H:%M} | {row['Event']}"
                          for _, row in events.iterrows()]
                index = st.selectbox('Choose event', list(range(len(labels))), format_func=lambda i: labels[i])
                row = events.iloc[index]
                st.caption(f"{row['Window']}. {row['Details']}")
                st.button('Use event time', on_click=use_event, args=(row.to_dict(),))
                st.download_button('Download event results CSV', events.to_csv(index=False), 'solar_events.csv', 'text/csv')
                if 'event_note' in st.session_state:
                    st.caption(st.session_state['event_note'])


@st.cache_data(show_spinner=False, max_entries=3, ttl=86400)
def magnetic_model(when):
    from sunpy.net import Fido, attrs as a
    from sunkit_magex import pfss
    from sunkit_magex.pfss.tracing import PythonTracer
    from astropy.time import Time
    results = Fido.search(a.Time(when-dt.timedelta(hours=6), when+dt.timedelta(hours=6)),
                          a.Instrument('GONG'))
    if len(results) == 0 or len(results[0]) == 0:
        raise ValueError('No GONG synoptic magnetogram within six hours.')
    times = results[0]['Start Time']
    index = np.argmin(np.abs((times-Time(when)).to_value(u.s)))
    with tempfile.TemporaryDirectory() as folder:
        files = Fido.fetch(results[0, int(index)], path=str(Path(folder)/'{file}'))
        if not files:
            raise ValueError('Unable to download GONG magnetogram.')
        gong = Map(str(files[0]))
        field = pfss.pfss(pfss.Input(gong, 25, 2.5))
        lon, lat = np.meshgrid(np.arange(0, 360, 30), np.arange(-60, 61, 30))
        seeds = SkyCoord(lon.ravel()*u.deg, lat.ravel()*u.deg,
                         1.02*u.R_sun, frame=field.coordinate_frame)
        lines = PythonTracer().trace(seeds, field)
        model = [(line.coords, bool(line.is_open)) for line in lines if len(line.coords) > 1]
        return model, gong.date.isot


def inspect_sources(png, points, bounds, key):
    if not points:
        st.image(png)
        return
    image = Image.open(io.BytesIO(png))
    click = streamlit_image_coordinates(image, use_column_width='always', key=key)
    st.caption('Click inside or near a radio circle. Overlapping sources can be selected below.')
    if click is None or not click.get('width') or not click.get('height'):
        return
    x = click['x']/click['width']
    y = click['y']/click['height']
    left, top, right, bottom = bounds
    if not (left <= x <= right and top <= y <= bottom):
        st.info('Click inside the solar plotting area.')
        return
    matches = []
    for point in points:
        dx = (x-point['cx'])*image.width
        dy = (y-point['cy'])*image.height
        distance = np.hypot(dx, dy)
        radius = point['rx']*image.width
        if distance <= radius+5:
            matches.append((abs(distance-radius), point))
    if not matches:
        st.info('No plotted radio source at this location.')
        return
    matches.sort(key=lambda item: item[0])
    options = [point for _, point in matches]
    index = st.selectbox('Radio source', range(len(options)),
                         format_func=lambda i: f"{options[i]['frequency MHz']:.3f} MHz | CSV row {options[i]['CSV row']}",
                         key=f'{key}_{click.get("unix_time", 0)}')
    point = options[index]
    details = {k: v for k, v in point.items() if k not in ('cx', 'cy', 'rx')}
    st.dataframe(pd.DataFrame([details]), hide_index=True)
    st.caption('Radius is the supplied angular source radius; the CSV does not specify an uncertainty model.')


st.set_page_config(page_title='SunRISE Visualization', layout='wide')
st.markdown("""
<style>
[data-testid="stToolbar"] {
    display: none;
}
#MainMenu {
    visibility: hidden;
}
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)
st.title('SunRISE Visualization')
st.caption('Archived solar images with radio localization overlays')
st.caption('Assumes radio x/y are Earth-view helioprojective arcseconds and radius is an angular radius.')

file = st.sidebar.file_uploader('Radio localization CSV', type='csv')
use_example = st.sidebar.checkbox('Use radii data', True)
if file is None and use_example:
    path = Path(__file__).parent / 'radii-2.csv'
    if path.exists():
        file = io.BytesIO(path.read_bytes())
        file.name = 'radii-2.csv'
    else:
        st.sidebar.warning('radii-2.csv was not found. Upload your radio data.')
columns = ['frequency MHz', 'Radius arcsec', 'x pos', 'y pos']
radio = pd.DataFrame(columns=columns, dtype=float)
if file is not None:
    try:
        radio, rejected = load_radio(file)
        st.sidebar.write(f'{len(radio)} valid sources; {rejected} rejected rows')
    except Exception as error:
        st.sidebar.error(str(error))

event_search()
mode = st.sidebar.radio('Output', ['Image', 'Movie'], key='output_mode')
date = st.sidebar.date_input('Start date (UTC)', dt.date(2024, 1, 29), key='obs_date')
time = st.sidebar.time_input('Start time (UTC)', dt.time(5, 0), step=60, key='obs_time')
start = dt.datetime.combine(date, time)
end = start
cadence, fps = 5, 4
if mode == 'Movie':
    end_date = st.sidebar.date_input('End date (UTC)', date, key='obs_end_date')
    end_time = st.sidebar.time_input('End time (UTC)', dt.time(6, 0), step=60, key='obs_end_time')
    end = dt.datetime.combine(end_date, end_time)
    cadence = st.sidebar.number_input('Minutes between frames', 1, 120, 5, key='movie_cadence')
    fps = st.sidebar.number_input('Frames per second', 1, 20, 4)
frames = int((end-start).total_seconds() // (60*cadence)) + 1
if mode == 'Movie':
    st.sidebar.write(f'{max(0, frames)} requested frames')
show_ovro = st.sidebar.checkbox('Show OVRO-LWA spectrogram', True)
spec_window = st.sidebar.number_input('Spectrogram minutes on each side', 1, 120, 15) if show_ovro and mode == 'Image' else 15
if show_ovro:
    st.sidebar.caption('OVRO daily files can be large. Archive retrieval may take time.')
selected = st.sidebar.multiselect('Solar images', [name for name in SOURCES if name != 'HMI Magnetogram'], default=['LASCO C3', 'LASCO C2', 'AIA 171'])
names = [name for name in SOURCES if name in selected]
show_hmi = st.sidebar.checkbox('Show HMI magnetogram', False)
show_pfss = st.sidebar.checkbox('Show modeled coronal magnetic fields', False)
if show_hmi or show_pfss:
    st.sidebar.caption('Magnetic context uses the selected start time.')
show_radio = st.sidebar.checkbox('Show radio localizations', True)
freq = (1., 100.)
if not radio.empty:
    lo = float(radio['frequency MHz'].min())
    hi = float(radio['frequency MHz'].max())
    freq = st.sidebar.slider('Frequency range (MHz)', lo, hi, (lo, hi)) if lo < hi else (lo, hi)
filtered = radio[radio['frequency MHz'].between(*freq)].copy()
opacity = st.sidebar.slider('Radio circle opacity', .05, 1., .6)
boundaries = st.sidebar.checkbox('Show 15 and 23 solar radii', True)
tolerance = st.sidebar.number_input('Maximum archive time difference (minutes)', 1, 120, 20)
window = st.sidebar.number_input('Radio time matching ± minutes', 1, 60, 5) if 'time_utc' in radio else None
rsun = sun.angular_radius(start).to_value(u.arcsec)
view = st.sidebar.selectbox('Field of view', ['Automatic', 'Fit radio sources', 'Manual'])
limit = (30 if 'LASCO C3' in names else 6.5 if 'LASCO C2' in names else 1.35)*rsun
if view == 'Fit radio sources' and not filtered.empty:
    limit = max(limit, 1.05*(filtered['x pos'].abs()+filtered['Radius arcsec']).max(), 1.05*(filtered['y pos'].abs()+filtered['Radius arcsec']).max())
if view == 'Manual':
    limit = st.sidebar.number_input('Half-width (solar radii)', 0.5, 100., 30.)*rsun
solar_tab, data_tab = st.tabs(['Solar mapping', 'Radio data and analysis'])

with solar_tab:
    if st.button('Generate', type='primary'):
        st.session_state.pop('result', None)
        if not names:
            st.error('Select at least one solar image.')
        elif end < start or frames < 1 or frames > 60 or (mode == 'Movie' and frames < 2):
            st.error('Choose a valid time range with 2–60 movie frames.')
        else:
            try:
                progress = st.progress(0.)
                records, images, spectra = [], [], []
                source_points, source_bounds = [], []
                hmi_png, pfss_png, magnet_notes = None, None, []
                hmi_date, gong_date = None, None
                hmi_jp2, pfss_csv, pfss_aia_date = None, None, None
                magnetic_rows = filtered
                if window is not None:
                    delta = (filtered['time_utc']-pd.Timestamp(start, tz='UTC')).abs()
                    magnetic_rows = filtered[delta <= pd.Timedelta(minutes=window)]
                if show_hmi:
                    try:
                        with st.spinner('Retrieving HMI magnetogram...'):
                            hmi_png, hmi_dates, _, _, _ = make_plot(start, ['HMI Magnetogram'], magnetic_rows,
                                opacity, False, 1.35*rsun, freq, tolerance, show_radio)
                            hmi_date = hmi_dates['HMI Magnetogram']
                            hmi_jp2 = download_image('HMI Magnetogram', start)
                    except Exception as error:
                        magnet_notes.append(f'HMI: {error}')
                if show_pfss:
                    try:
                        with st.spinner('Retrieving GONG data and calculating PFSS field lines...'):
                            fieldlines, gong_date = magnetic_model(start)
                            pfss_png, pfss_dates, _, _, _ = make_plot(start, ['AIA 193'], magnetic_rows,
                                opacity, False, 2.6*rsun, freq, tolerance, show_radio, fieldlines)
                            pfss_aia_date = pfss_dates['AIA 193']
                            model_rows = []
                            for number, (coords, is_open) in enumerate(fieldlines):
                                lon = coords.spherical.lon.to_value(u.deg)
                                lat = coords.spherical.lat.to_value(u.deg)
                                radius = coords.spherical.distance.to_value(u.R_sun)
                                model_rows.append(pd.DataFrame({
                                    'Field line': number, 'Open': is_open,
                                    'Carrington longitude deg': lon, 'Carrington latitude deg': lat,
                                    'Radius Rsun': radius, 'GONG map UTC': gong_date,
                                }))
                            if model_rows:
                                pfss_csv = pd.concat(model_rows).to_csv(index=False)
                    except Exception as error:
                        magnet_notes.append(f'PFSS: {error}')
                ovro_data, links, notes = [], {}, []
                spec_start = start if mode == 'Movie' else start-dt.timedelta(minutes=spec_window)
                spec_end = end if mode == 'Movie' else start+dt.timedelta(minutes=spec_window)
                if show_ovro:
                    with st.spinner('Retrieving OVRO-LWA measurements for the selected UTC interval...'):
                        ovro_data, links, notes = load_ovro(spec_start, spec_end)
                    limits = spectrum_limits(ovro_data)
                for i in range(frames):
                    when = start + dt.timedelta(minutes=i*cadence)
                    rows = filtered
                    if window is not None:
                        delta = (rows['time_utc']-pd.Timestamp(when, tz='UTC')).abs()
                        rows = rows[delta <= pd.Timedelta(minutes=window)]
                    png, dates, count, points, bounds = make_plot(when, names, rows, opacity, boundaries, limit, freq, tolerance, show_radio)
                    images.append(png)
                    source_points.append(points)
                    source_bounds.append(bounds)
                    if show_ovro:
                        spectra.append(make_spectrum(ovro_data, spec_start, spec_end, when, limits))
                    records.append({'Requested UTC': when.isoformat(), **dates, 'Sources plotted': count})
                    progress.progress((i+1)/frames)
                result = images[0]
                ovro_movie, combined = None, None
                if mode == 'Movie':
                    result = make_movie(images, fps)
                    if ovro_data:
                        ovro_movie = make_movie(spectra, fps)
                        combined = make_movie(images, fps, spectra)
                st.session_state['result'] = {
                    'mode': mode, 'result': result, 'records': records,
                    'images': images, 'spectra': spectra, 'ovro_movie': ovro_movie,
                    'combined': combined, 'links': links, 'notes': notes,
                    'ovro_file': spectrum_data(ovro_data) if ovro_data else None,
                    'static': window is None,
                    'source_points': source_points, 'source_bounds': source_bounds,
                    'hmi_png': hmi_png, 'pfss_png': pfss_png, 'hmi_date': hmi_date,
                    'gong_date': gong_date, 'magnet_notes': magnet_notes,
                    'hmi_jp2': hmi_jp2, 'pfss_csv': pfss_csv, 'pfss_aia_date': pfss_aia_date,
                    'generation_key': dt.datetime.now(dt.timezone.utc).isoformat(),
                }
            except Exception as error:
                st.error(f'Generation failed: {error}')
    if 'result' in st.session_state and 'source_points' not in st.session_state['result']:
        st.session_state.pop('result')
    if 'result' in st.session_state:
        saved = st.session_state['result']
        kind = saved['mode']
        result = saved['result']
        images = saved['images']
        spectra = saved['spectra']
        st.caption('Last generated result — click Generate after changing settings.')
        if kind == 'Movie' and saved['static']:
            st.caption('Radio positions are static when the input has no timestamps.')
        for note in saved['notes']:
            st.warning(note)
        frame = 1
        if kind == 'Movie':
            if saved['combined']:
                st.video(saved['combined'])
                st.download_button('Download synchronized movie MP4', saved['combined'], 'sunrise_ovro.mp4', 'video/mp4')
            else:
                st.video(result)
            st.download_button('Download solar movie MP4', result, 'sunrise.mp4', 'video/mp4')
            if saved['ovro_movie']:
                st.download_button('Download spectrogram movie MP4', saved['ovro_movie'], 'ovro_movie.mp4', 'video/mp4')
            frame = st.slider('Preview frame', 1, len(images), 1)
        if spectra:
            solar_col, spec_col = st.columns(2)
            with solar_col:
                inspect_sources(images[frame-1], saved['source_points'][frame-1],
                                saved['source_bounds'][frame-1], f"{saved['generation_key']}_{frame}")
            with spec_col:
                st.image(spectra[frame-1])
            st.caption('The red marker shows the requested UTC time of the solar frame. The spectrum uses up to 1,200 sampled time points per day.')
            if saved['ovro_file']:
                st.download_button('Download spectrogram PNG', spectra[frame-1], 'ovro_spectrum.png', 'image/png')
                st.download_button('Download plotted OVRO measurements (NPZ)', saved['ovro_file'], 'ovro_data.npz', 'application/octet-stream')
            for day, url in saved['links'].items():
                st.link_button(f'Download original OVRO FITS — {day}', url)
            st.caption('OVRO-LWA data: NJIT / OVSA. Cite the dataset and follow the OVSA data policy.')
            st.markdown('[OVRO-LWA data portal and policy](https://ovsa.njit.edu/lwa/) · [AWS open data](https://registry.opendata.aws/ovrolwasolar/)')
        else:
            inspect_sources(images[frame-1], saved['source_points'][frame-1],
                            saved['source_bounds'][frame-1], f"{saved['generation_key']}_{frame}")
        for note in saved['magnet_notes']:
            st.warning(note)
        if saved['hmi_png']:
            st.subheader('HMI photospheric magnetogram')
            st.caption(f"Helioviewer observation: {saved['hmi_date']} UTC. Contrast-stretched preview, not calibrated magnetic-field strength.")
            st.image(saved['hmi_png'])
            st.download_button('Download HMI preview PNG', saved['hmi_png'], 'hmi.png', 'image/png')
            if saved['hmi_jp2']:
                st.download_button('Download Helioviewer HMI JP2', saved['hmi_jp2'], 'hmi.jp2', 'image/jp2')
        if saved['pfss_png']:
            st.subheader('Modeled coronal magnetic field — PFSS')
            st.caption(f"GONG synoptic map: {saved['gong_date']} UTC. AIA 193: {saved['pfss_aia_date']} UTC. Cyan: open; orange: other modeled lines. Source surface: 2.5 solar radii. This is a model, not a direct measurement.")
            st.image(saved['pfss_png'])
            st.download_button('Download PFSS preview PNG', saved['pfss_png'], 'pfss.png', 'image/png')
            if saved['pfss_csv']:
                st.download_button('Download modeled field-line coordinates CSV', saved['pfss_csv'], 'pfss_field_lines.csv', 'text/csv')
        st.download_button('Download solar frame PNG', images[frame-1], 'sunrise.png', 'image/png')
        metadata = pd.DataFrame(saved['records'])
        st.dataframe(metadata)
        st.download_button('Download observation metadata', metadata.to_csv(index=False), 'observations.csv', 'text/csv')


with data_tab:
    st.subheader('Radio frequency vs. projected heliocentric distance')
    if filtered.empty:
        st.info('Upload radio localization data to view the plot.')
    else:
        filtered['Projected distance Rsun'] = np.hypot(filtered['x pos'], filtered['y pos'])/rsun
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(filtered['Projected distance Rsun'], filtered['frequency MHz'], c=filtered['frequency MHz'], cmap='turbo', norm=LogNorm(vmin=freq[0], vmax=max(freq[1], freq[0]*1.00001)))
        ax.set_yscale('log')
        ax.set_xlabel('Projected heliocentric distance (solar radii)')
        ax.set_ylabel('Radio frequency (MHz)')
        ax.grid(alpha=.2)
        fig.tight_layout()
        st.pyplot(fig)
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=200)
        plt.close(fig)
        st.caption(f'Distance uses the apparent solar radius at the selected start time ({rsun:.2f} arcsec). Frequency-filtered rows; not a 3D distance.')
        st.download_button('Download frequency-distance plot', buffer.getvalue(), 'frequency_distance.png', 'image/png')
        st.dataframe(filtered)
        st.download_button('Download filtered radio data', filtered.to_csv(index=False), 'radio_filtered.csv', 'text/csv')
        st.download_button('Download all valid radio data', radio.to_csv(index=False), 'radio_valid.csv', 'text/csv')
    if file is not None:
        st.download_button('Download original CSV', file.getvalue(), file.name, 'text/csv')
