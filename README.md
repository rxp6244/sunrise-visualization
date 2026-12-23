# SunRISE Visualization

This project is a Python application that displays archived solar images, radio localization data, and OVRO-LWA spectrograms for the SunRISE mission. The interface is built using Streamlit.

## Solar Mapping

The application retrieves solar images from Helioviewer using hvpy. Users can select LASCO C2, LASCO C3, AIA 171, AIA 193, and AIA 304 images.

SunPy and reproject are used to align the images on a common coordinate system. Matplotlib is used to display the combined solar image with a white background and black text.

The axes automatically adjust based on the selected instruments. When only EUV images are selected, the image zooms in on the Sun.

## Radio Localizations

Radio localization data is loaded from radii-2.csv by default. Users can also upload their own CSV file.

Each radio source is displayed as a circle based on its position and angular radius. The circles are colored by frequency.

Users can change the frequency range, adjust the opacity, and turn the radio localizations on or off.

## OVRO-LWA Spectrograms

The application automatically retrieves archived OVRO-LWA spectrogram data based on the selected UTC date and time.

The spectrogram displays radio frequency and flux density over time alongside the solar overlay. A red line identifies the requested observation time.

If OVRO data is unavailable for the selected time, the application displays a warning.

## Movie Generation

Users can select a start and end date and time, the time between frames, and the playback speed.

The application can generate three types of movies:

- Solar overlay movie
- OVRO spectrogram movie
- Combined solar overlay and spectrogram movie

The time marker on the spectrogram moves with the solar movie frames.

If the radio localization data does not contain timestamps, the same radio positions are used in each frame.

## Radio Frequency vs. Heliocentric Distance

The application calculates the projected distance of each radio source from the center of the Sun using its x and y positions.

The distance is divided by the apparent solar radius to express it in solar radii.

The scatter plot allows users to investigate the relationship between radio frequency and heliocentric distance. The calculated distance is two-dimensional, not a true three-dimensional distance.

## Data Downloads

Users can download:

- Solar overlay images
- Solar overlay movies
- OVRO spectrogram images
- OVRO spectrogram movies
- Combined movies
- Original OVRO FITS data
- Sampled spectrogram data in NPZ format
- Radio localization CSV files
- Observation metadata
- Frequency versus heliocentric distance plots

## Python Libraries

- Streamlit: creates the user interface.
- NumPy: performs numerical calculations.
- Pandas: reads and filters CSV data.
- Matplotlib: creates images and plots.
- hvpy: retrieves solar images from Helioviewer.
- SunPy: handles solar images and coordinates.
- Astropy: handles astronomical coordinates and FITS data.
- reproject: aligns solar images.
- ImageIO: creates movies.
- Requests: retrieves OVRO data.
- Glymur: handles JPEG 2000 solar images.

## Installation

Install the required libraries:

    pip install -r requirements.txt

Run the application:

    streamlit run app.py

## Data Sources

- [Helioviewer](https://helioviewer.org/)
- [OVRO-LWA Solar Data Portal](https://ovsa.njit.edu/lwa/)
- [OVRO-LWA AWS Data Archive](https://registry.opendata.aws/ovrolwasolar/)

OVRO-LWA data is provided by NJIT and the OVRO-LWA solar team.
Users should follow the OVSA data policy when using these
observations for research or publications.
