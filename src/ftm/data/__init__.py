"""Data ingestion with provenance.

Every dataset carries a provenance record (source, URL, retrieval time, SHA-256 of the raw bytes, licence class and
the meaning of its timestamps). Licence classes decide what may be redistributed:

public-domain        U.S. government works: SEC XBRL, Census M3, BLS PPI (via FRED), Treasury, Federal Reserve
vendor-derived-only  market data from Yahoo Finance and Moody's series on FRED: used locally; only derived
                     statistics (realised volatility, correlations, detector outputs) are exported
synthetic            simulated with a recorded seed
user-upload          CSV files supplied by the user
"""
