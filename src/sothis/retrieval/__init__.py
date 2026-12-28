"""Free retrieval of a planet's atmosphere from the merged planet spectra (``sothis retrieve``).

BeAR (https://github.com/NewStrangeWorlds/BeAR) computes the emission spectrum;
its own high-resolution likelihood is made for time series of transiting and
close-in planets, so the observed side is done here:

    opacities   petitRADTRANS line-by-line files -> BeAR tables
    forward     parameters -> BeAR spectrum -> rotation, resolution, contrast
    data        merged spectra -> filtered pieces of spectrum per night
    likelihood  flux scales per night, error scales per piece of spectrum
    retrieve    priors, nested sampling, results, plots and CCF templates
"""
