"""Fixed ACRAS connection settings and default station selection."""

ACRAS_SERVER_URL = "wss://acras.iav.ch/api/live"
ACRAS_STATION_IDS = (100000000, 100000050)
ACRAS_TIMEZONE = "Europe/Zurich"
ACRAS_ZONE_ID = "01a0435f-514a-7e54-b78e-51552112e6be"
ACRAS_CHANNELS = ("FLIGHTS", "METEO", "SONIC")
ACRAS_STATIONS = {
    100000000: {
        "coordinates": (46.3084315, 6.13360817, 454.3),
    },
    100000050: {
        "coordinates": (46.307697223, 6.182436939, 387.6),
    },
}
