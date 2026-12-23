import datetime as dt
import io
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
show_ovro = st.sidebar.checkbox('Show OVRO-LWA spectrogram', True)
spec_window = st.sidebar.number_input('Spectrogram minutes on each side', 1, 120, 15) if show_ovro and mode == 'Image' else 15
if show_ovro:
    st.sidebar.caption('OVRO daily files can be large. Archive retrieval may take time.')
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
                    png, dates, count = make_plot(when, names, rows, opacity, boundaries, limit, freq, tolerance, show_radio)
                    images.append(png)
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
                }
            except Exception as error:
                st.error(f'Generation failed: {error}')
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
                st.image(images[frame-1])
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
            st.image(images[frame-1])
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
