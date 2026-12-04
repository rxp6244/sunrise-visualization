# SunRISE Visualization

This project is a Python application that displays archived solar images with radio localization data for the SunRISE mission. The interface is built using Streamlit so users can interact with the images and data.

## Solar Mapping

The code retrieves solar images from Helioviewer using hvpy. Users can select LASCO C2, LASCO C3, AIA 171, AIA 193, and AIA 304 images. SunPy and reproject are used to align the images on a common coordinate system. Matplotlib is used to create the combined image with a white background and black text.

The axes automatically adjust depending on the selected instruments. When only EUV images are selected, the image zooms in on the Sun. When coronagraph images are selected, the field of view becomes larger.

## Radio Localizations

The code reads radio localization data from a CSV file using pandas. Each radio source is displayed as a circle based on its position and angular radius. The circles are colored by frequency. Users can change the frequency range, adjust the opacity, and turn the radio localizations on or off.

The CSV contains the frequency in MHz, radius in arcseconds, x position, and y position. It can also contain a time_utc column. The code assumes the x and y positions are Earth-view helioprojective arcseconds and the radius is an angular radius.

## Movie Generation

Users can select a start and end date and time, the time between frames, and the playback speed. The code retrieves solar images for each requested frame and combines them into an MP4 movie using ImageIO. If the radio data does not contain timestamps, the same radio positions are used in each frame.

## OVRO Spectrograms

The code searches the OVRO-LWA archive for quicklook spectrogram images based on the selected start date. These images show radio intensity across different frequencies and times. Users can also upload a spectrogram manually. The spectrograms are displayed separately and are not synchronized with the movie frames.

## Radio Frequency vs. Heliocentric Distance

The code calculates the projected distance of each radio source from the center of the Sun using its x and y positions. This distance is divided by the apparent solar radius at the selected start time to express it in solar radii.

The scatter plot shows the relationship between radio frequency and projected heliocentric distance. This allows users to study the relationship between radio emissions and their locations instead of only looking at the solar overlay. The calculated distance is two-dimensional, not a true three-dimensional distance.

## Data Downloads

Users can download solar overlay images, MP4 movies, observation metadata, available spectrogram images, radio localization CSV files, and the frequency versus distance plot.

## Python Libraries

- Streamlit: creates the user interface.
- NumPy: performs numerical calculations.
- Pandas: reads and filters CSV data.
- Matplotlib: creates images and plots.
- hvpy: retrieves solar images from Helioviewer.
- SunPy: handles solar images and coordinates.
- Astropy: handles astronomical coordinates and units.
- reproject: aligns solar images.
- ImageIO: creates movies and reads images.
- Requests: retrieves OVRO spectrograms from the archive.
