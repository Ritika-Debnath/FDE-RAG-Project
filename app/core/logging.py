# THIS FILE IS SPECIALLY CREATED TO "CONFIGURE THE LOGGING SETTINGS FOR THE APPLICATION".
# the difference between "logging.py" and "config.py" is that --->
#  "logging.py" is used to configure the logging settings for the application,
#    while "config.py" is used to define the configuration settings for the application.

import logging

def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )