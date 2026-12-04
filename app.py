import datetime as dt
import io
import tempfile
import requests
import re
from urllib.parse import urljoin
from sunpy.coordinates import sun
from pathlib import Path

import hvpy
from hvpy.datasource import DataSource
import imageio.v2 as imageio
import matplotlib.pyplot as plt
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


def make_plot(time, names, radio, opacity, boundaries, limit, freq_range, tolerance, show_radio):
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
        for i, (_, row) in enumerate(radio.iterrows()):
            if (np.isfinite(px.value[i]) and np.isfinite(py.value[i])
                    and abs(row['x pos']) <= limit + row['Radius arcsec']
                    and abs(row['y pos']) <= limit + row['Radius arcsec']):
                ax.add_patch(Circle((px.value[i], py.value[i]), row['Radius arcsec']/scale,
                                    fill=False, edgecolor=cmap(norm(row['frequency MHz'])),
                                    linewidth=0.8, alpha=opacity))
                count += 1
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
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=120, facecolor='white')
        return buffer.getvalue(), dates, count
    finally:
        plt.close(fig)



@st.cache_data(ttl=3600)
def ovro_files(day):
    base = 'https://ovsa.njit.edu/lwa-data/qlook_spectra/' + day.strftime('%Y%m%d') + '/'
    response = requests.get(base, timeout=20)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    names = sorted(set(re.findall(r'\d{8}-\d{6}-lwa_beam\.png', response.text)))
    return [(name, urljoin(base, name)) for name in names if name.startswith(day.strftime('%Y%m%d'))]


@st.cache_data(ttl=3600, max_entries=12)
def ovro_image(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    imageio.imread(io.BytesIO(response.content))
    return response.content


st.set_page_config(page_title='SunRISE Visualization', layout='wide')
st.title('SunRISE Visualization')
st.caption('Archived solar images with radio localization overlays')
st.caption('Assumes radio x/y are Earth-view helioprojective arcseconds and radius is an angular radius.')

file = st.sidebar.file_uploader('Radio localization CSV', type='csv')
use_example = st.sidebar.checkbox('Use example radio data', False)
if file is None and use_example:
    file = io.BytesIO((Path(__file__).parent / 'example_localizations.csv').read_bytes())
    file.name = 'example_localizations.csv'
columns = ['frequency MHz', 'Radius arcsec', 'x pos', 'y pos']
radio = pd.DataFrame(columns=columns, dtype=float)
if file is not None:
    try:
        radio, rejected = load_radio(file)
        st.sidebar.write(f'{len(radio)} valid sources; {rejected} rejected rows')
    except Exception as error:
        st.sidebar.error(str(error))

mode = st.sidebar.radio('Output', ['Image', 'Movie'])
date = st.sidebar.date_input('Start date (UTC)', dt.date(2024, 1, 29))
time = st.sidebar.time_input('Start time (UTC)', dt.time(5, 0))
start = dt.datetime.combine(date, time)
end = start
cadence, fps = 5, 4
if mode == 'Movie':
    end_date = st.sidebar.date_input('End date (UTC)', date)
    end_time = st.sidebar.time_input('End time (UTC)', dt.time(6, 0))
    end = dt.datetime.combine(end_date, end_time)
    cadence = st.sidebar.number_input('Minutes between frames', 1, 120, 5)
    fps = st.sidebar.number_input('Frames per second', 1, 20, 4)
frames = int((end-start).total_seconds() // (60*cadence)) + 1
if mode == 'Movie':
    st.sidebar.write(f'{max(0, frames)} requested frames')
selected = st.sidebar.multiselect('Solar images', list(SOURCES), default=['LASCO C3', 'LASCO C2', 'AIA 171'])
names = [name for name in SOURCES if name in selected]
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
solar_tab, ovro_tab, data_tab = st.tabs(['Solar mapping', 'OVRO spectrogram', 'Radio data and analysis'])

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
                records, images = [], []
                for i in range(frames):
                    when = start + dt.timedelta(minutes=i*cadence)
                    rows = filtered
                    if window is not None:
                        delta = (rows['time_utc']-pd.Timestamp(when, tz='UTC')).abs()
                        rows = rows[delta <= pd.Timedelta(minutes=window)]
                    png, dates, count = make_plot(when, names, rows, opacity, boundaries, limit, freq, tolerance, show_radio)
                    images.append(png)
                    records.append({'Requested UTC': when.isoformat(), **dates, 'Sources plotted': count})
                    progress.progress((i+1)/frames)
                result = images[0]
                if mode == 'Movie':
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder)/'movie.mp4'
                        with imageio.get_writer(str(path), fps=fps, codec='libx264') as writer:
                            for png in images:
                                writer.append_data(imageio.imread(io.BytesIO(png))[:, :, :3])
                        result = path.read_bytes()
                st.session_state['result'] = (mode, result, records, images)
            except Exception as error:
                st.error(f'Generation failed: {error}')
    if 'result' in st.session_state:
        kind, result, records, images = st.session_state['result']
        st.caption('Last generated result — click Generate after changing settings.')
        if kind == 'Movie' and window is None:
            st.caption('Radio positions are static when the input has no timestamps.')
        if kind == 'Movie':
            st.video(result)
            st.download_button('Download MP4', result, 'sunrise.mp4', 'video/mp4')
            frame = st.slider('Preview frame', 1, len(images), 1)
            st.image(images[frame-1])
        else:
            st.image(result)
            st.download_button('Download PNG', result, 'sunrise.png', 'image/png')
        metadata = pd.DataFrame(records)
        st.dataframe(metadata)
        st.download_button('Download observation metadata', metadata.to_csv(index=False), 'observations.csv', 'text/csv')

with ovro_tab:
    st.subheader('OVRO-LWA beamformer spectrograms')
    day = date
    st.write(f'Observation date: {day}')
    st.caption('Daily archive quicklooks. Check the time axes for overlap with your solar observation.')
    st.link_button('OVRO-LWA data portal (FITS and other products)', 'https://www.ovsa.njit.edu/lwadata-query')
    if st.button('Find spectrograms'):
        st.session_state.pop('ovro', None)
        try:
            st.session_state['ovro'] = (day, ovro_files(day))
        except Exception as error:
            st.error(f'Archive request failed: {error}')
    if 'ovro' in st.session_state and st.session_state['ovro'][0] == day:
        files = dict(st.session_state['ovro'][1])
        if files:
            name = st.selectbox('Available spectrograms', list(files))
            try:
                picture = ovro_image(files[name])
                st.image(picture, caption=name)
                st.download_button('Download spectrogram PNG', picture, name, 'image/png')
            except Exception as error:
                st.error(str(error))
        else:
            st.info('No quicklook files found for this date. Try the data portal or upload a spectrogram.')
    upload = st.file_uploader('Optional OVRO spectrogram PNG', type=['png', 'jpg', 'jpeg'])
    if upload is not None:
        st.image(upload, caption='User-supplied spectrogram; verify date and time.')
        st.download_button('Download uploaded spectrogram', upload.getvalue(), upload.name)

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
