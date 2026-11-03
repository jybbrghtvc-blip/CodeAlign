FROM python@sha256:d98cc29d3266e535dd9da1099688d9cb3ca4753813571e071763d17725460962
COPY docker/pytest/requirements.lock /opt/requirements.lock
COPY data/pytest_wheels/ /opt/wheels/
RUN python -c "import sys; assert sys.version_info >= (3, 11)" \
 && python -m pip install --no-index --no-deps --no-compile --require-hashes --only-binary=:all: --no-cache-dir --find-links=/opt/wheels -r /opt/requirements.lock \
 && python -c "import pytest,iniconfig,packaging,pluggy,pygments; assert pytest.__version__ == '9.0.3'" \
 && rm -rf /opt/wheels
ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 TZ=UTC
USER 65534:65534
WORKDIR /tmp
