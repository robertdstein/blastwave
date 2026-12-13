"""
Model for a Source
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib import pyplot as plt
from pydantic import BaseModel, computed_field

from blastwave.models.host import HOST_PREFIX, Host, get_offset
from blastwave.models.observation import Observation
from blastwave.models.parquet import pydantic_to_arrow_schema
from blastwave.utils import (
    get_crossmatch_path,
    get_photometry_path,
    get_source_path,
    plot_lightcurve,
)

logger = logging.getLogger(__name__)

FID_MAPPING = {
    "g": "1",
    "r": "2",
    "i": "3",
    "u": "-1",
    "z": "-2",
    "y": "-3",
}

# A TNS match gives the redshift of the source itself within this offset,
# in arcseconds
MAX_TNS_OFFSET = 0.8


def get_tns_matches(crossmatches: dict | None) -> list[dict]:
    """
    Get the TNS matches close enough to be the source itself

    :param crossmatches: Dictionary of crossmatches, keyed by catalog
    :return: TNS matches within MAX_TNS_OFFSET, nearest first
    """
    matches = (crossmatches or {}).get("TNS", [])
    close = [match for match in matches if get_offset(match) <= MAX_TNS_OFFSET]
    return sorted(close, key=get_offset)


def get_tns_fields(crossmatches: dict | None) -> dict:
    """
    Get the TNS name and redshift of the source itself

    The nearest match close enough to be the source gives the name, without
    the prefix TNS puts in front of it, which goes out of date as an object is
    classified. The redshift comes from the nearest of those matches to report
    one, TNS leaving it out for a source it holds no classification for. TNS
    gives no uncertainty, so none is recorded.

    :param crossmatches: Dictionary of crossmatches, keyed by catalog
    :return: Fields the TNS match gives, empty if there is no match
    """
    matches = get_tns_matches(crossmatches)

    if not matches:
        return {}

    fields: dict = {"tns_name": matches[0].get("name")}

    for match in matches:
        if match.get("redshift") is not None:
            fields["source_redshift"] = float(match["redshift"])
            fields["source_redshift_origin"] = "TNS"
            break

    return fields


class Source(BaseModel):
    """
    Model for a Source
    """

    objectid: str
    jd: float
    ztfid: str | None = None
    lsstid: str | None = None
    tns_name: str | None = None
    ra: float
    dec: float
    host: Host | None = None
    source_redshift: float | None = None
    source_redshift_error: float | None = None
    source_redshift_origin: str | None = None
    photometry: list[Observation]
    crossmatches: dict[str, list[dict]] | None = None

    @computed_field
    @property
    def redshift(self) -> float | None:
        """
        Get redshift, preferring the source redshift over the host redshift

        :return: Redshift of the source if known, else that of its host
        """
        if self.source_redshift is not None:
            return self.source_redshift
        return self.host.redshift if self.host else None

    @computed_field
    @property
    def redshift_error(self) -> float | None:
        """
        Get the error on the redshift reported by `redshift`

        :return: Error on the source redshift if known, else that of its host
        """
        if self.source_redshift is not None:
            return self.source_redshift_error
        return self.host.redshift_error if self.host else None

    @computed_field
    @property
    def photz(self) -> float | None:
        """
        Get the redshift `redshift_origin` names, of whichever kind it is

        A spectroscopic redshift fills this as well as `redshift`, as it does
        for the host, so this is set wherever an origin is.

        :return: Redshift of the source if known, else the photometric
            redshift of its host
        """
        if self.source_redshift is not None:
            return self.source_redshift
        return self.host.photz if self.host else None

    @computed_field
    @property
    def photz_error(self) -> float | None:
        """
        Get the error on the redshift reported by `photz`

        :return: Error on the source redshift if known, else that on the
            photometric redshift of its host
        """
        if self.source_redshift is not None:
            return self.source_redshift_error
        return self.host.photz_error if self.host else None

    @computed_field
    @property
    def redshift_origin(self) -> str | None:
        """
        Get the origin of the redshift reported by `redshift`

        :return: Origin of the source redshift if known, else that of its host
        """
        if self.source_redshift is not None:
            return self.source_redshift_origin
        return self.host.redshift_origin if self.host else None

    @computed_field
    @property
    def ndethist(self) -> int:
        """
        Get number of positive detections

        :return: Number of positive detections
        """
        return len(self.get_detections())

    @computed_field
    @property
    def filters(self) -> list[str]:
        """
        Get list of unique filters in detections

        :return: List of unique filters
        """
        return list(set(self.get_detections()["band"])) if self.ndethist > 0 else []

    @computed_field
    @property
    def ndetfilters(self) -> int:
        """
        Get number of unique filters in detections

        :return: Number of unique filters
        """
        return len(self.filters)

    @computed_field
    @property
    def jdstarthist(self) -> float:
        """
        Get JD of first positive detection

        :return: JD of first positive detection
        """
        return float(self.get_detections()["jd"].min()) if self.ndethist > 0 else np.nan

    @computed_field
    @property
    def jdendhist(self) -> float:
        """
        Get JD of last positive detection

        :return: JD of last positive detection
        """
        return float(self.get_detections()["jd"].max()) if self.ndethist > 0 else np.nan

    @computed_field
    @property
    def age(self) -> float:
        """
        Get age of source in days (time between first and last positive detection)

        :return: Age of source in days
        """
        return self.jdendhist - self.jdstarthist

    @computed_field
    @property
    def peak_mag(self) -> float:
        """
        Get peak magnitude of source (brightest positive detection)

        :return: Peak magnitude of source
        """
        return (
            float(self.get_detections()["magpsf"].min())
            if self.ndethist > 0
            else np.nan
        )

    @computed_field
    @property
    def median_ra(self) -> float:
        """
        Get median RA of source

        :return: Median RA of source
        """
        return (
            float(self.get_detections()["ra"].median()) if self.ndethist > 0 else np.nan
        )

    @computed_field
    @property
    def median_dec(self) -> float:
        """
        Get median Dec of source

        :return: Median Dec of source
        """
        return (
            float(self.get_detections()["dec"].median())
            if self.ndethist > 0
            else np.nan
        )

    def get_photometry(self) -> pd.DataFrame:
        """
        Get photometry as DataFrame

        :return: DataFrame of photometry
        """
        return pd.DataFrame([x.model_dump() for x in self.photometry])

    def get_crossmatches(self) -> dict[str, list[dict]]:
        """
        Get crossmatches as dict

        :return: Dictionary of crossmatches
        """
        return self.crossmatches if self.crossmatches else {}

    def get_detections(
        self,
        min_snr: float = 3.0,
        include_lsst_fp: bool = False,
    ) -> pd.DataFrame:
        """
        Get positive detections from photometry

        :param min_snr: Minimum SNR of positive detections
        :param include_lsst_fp: Include LSST FP detections
        :return: DataFrame of positive detections
        """
        df = self.get_photometry()
        if len(df) > 0:
            positive_det_mask = (
                df["isdiffpos"].astype(bool)
                & (pd.notnull(df["magpsf"]))
                & (df["snr"] > min_snr)
                & ~(df["magpsf"] > (df["diffmaglim"] + 1.0))
            )
            if not include_lsst_fp:
                lsst_mask = (df["det_type"] == "fp") & (df["survey"] == "LSST")
                positive_det_mask &= ~lsst_mask
            df = df[positive_det_mask].reset_index(drop=True)
        return df

    @classmethod
    def get_arrow_schema(cls, include_computed: bool = False) -> pa.Schema:
        """
        Function to return Arrow schema, with the host flattened into columns

        :param include_computed: Include computed fields from pydantic
        :return: Schema
        """
        schema = pydantic_to_arrow_schema(cls, include_computed=include_computed)

        # Store the host as flat columns, rather than a nested struct
        index = schema.get_field_index("host")
        schema = schema.remove(index)
        for i, field in enumerate(Host.get_arrow_schema()):
            schema = schema.insert(index + i, field)

        return schema

    @classmethod
    def from_lsst(cls, full_data: dict, photometry_df: pd.DataFrame) -> "Source":
        """
        Create Source object from raw ZTF alert

        :param full_data: Full alert data
        :param photometry_df: Photometry data
        :return: Source object
        """

        object_id = full_data["objectId"]

        try:
            ztf_id = full_data["aliases"]["ZTF"][0]
        except (IndexError, KeyError):
            ztf_id = None

        photometry = [
            Observation(**row) for row in photometry_df.to_dict(orient="records")
        ]

        crossmatches = full_data["cross_matches"]

        return cls(
            objectid=object_id,
            lsstid=object_id,
            ztfid=ztf_id,
            photometry=photometry,
            host=Host.from_crossmatches(crossmatches),
            ra=full_data["candidate"]["ra"],
            dec=full_data["candidate"]["dec"],
            jd=full_data["candidate"]["jd"],
            crossmatches=crossmatches,
            **get_tns_fields(crossmatches),
        )

    @classmethod
    def from_ztf(cls, full_data: dict, photometry_df: pd.DataFrame) -> "Source":
        """
        Create Source object from raw ZTF alert

        :param full_data: Full alert data
        :param photometry_df: Photometry data
        :return: Source object
        """
        object_id = full_data["objectId"]

        try:
            lsst_id = full_data["aliases"]["LSST"][0]
        except (IndexError, KeyError):
            lsst_id = None

        photometry = [
            Observation(**row) for row in photometry_df.to_dict(orient="records")
        ]

        crossmatches = full_data["cross_matches"]

        return cls(
            objectid=object_id,
            lsstid=lsst_id,
            ztfid=object_id,
            photometry=photometry,
            host=Host.from_crossmatches(crossmatches),
            ra=full_data["candidate"]["ra"],
            dec=full_data["candidate"]["dec"],
            jd=full_data["candidate"]["jd"],
            crossmatches=crossmatches,
            **get_tns_fields(crossmatches),
        )

    def show_lightcurve(self, min_snr: float = 3.0) -> plt.Figure:
        """
        Helper function for plotting lightcurve of source.

        :param min_snr: Minimum SNR of positive detections
        :return: Figure of light curve
        """
        df = self.get_detections(min_snr=min_snr)
        return plot_lightcurve(df)

    def get_trimmed_photometry(self, min_snr: float = 3.0) -> list[Observation]:
        """
        Trim photometry from source

        :param min_snr: Minimum SNR of positive detections
        :return: list of trimmed Observations
        """
        photometry_df = self.get_detections(min_snr=min_snr)
        return [Observation(**row) for row in photometry_df.to_dict(orient="records")]

    def to_json(self, trim_photometry: bool = True) -> str:
        """
        Convert to JSON

        :return: JSON representation of Source
        """
        data = self.model_dump(
            mode="json", exclude_defaults=True, exclude_computed_fields=True
        )
        df = (
            self.get_detections(min_snr=3.0)
            if trim_photometry
            else self.get_photometry()
        )
        df = df[list(Observation.model_fields.keys())]
        data["photometry"] = df.to_dict(orient="list")
        return json.dumps(data)

    @classmethod
    def from_json(cls, data: str) -> "Source":
        """
        Create Source object from JSON

        :param data: JSON representation of Source
        :return: Source object
        """
        d = json.loads(data)
        photometry_df = pd.DataFrame(d.pop("photometry"))
        photometry = [
            Observation(**row) for row in photometry_df.to_dict(orient="records")
        ]
        return cls(**d, photometry=photometry)

    def to_parquet(
        self, base_path: Path | str | None = None, trim_photometry: bool = False
    ) -> None:
        """
        Export photometry as parquet file

        :param base_path: Base directory
        :param trim_photometry: Store only positive detections
        :return: None
        """
        source_path = get_source_path(self.objectid, base_path)
        crossmatch_path = get_crossmatch_path(self.objectid, base_path)
        photometry_path = get_photometry_path(self.objectid, base_path)

        source_path.parent.mkdir(parents=True, exist_ok=True)
        crossmatch_path.parent.mkdir(parents=True, exist_ok=True)
        photometry_path.parent.mkdir(parents=True, exist_ok=True)

        # Split out photometry and crossmatches
        del_cols = ["photometry", "crossmatches"]

        # source metadata row, with the host flattened into columns
        meta_row = {
            k: v for k, v in self.model_dump().items() if k not in del_cols + ["host"]
        }
        meta_row.update((self.host or Host()).to_flat_dict())
        meta = pd.DataFrame([meta_row])

        schema = Source.get_arrow_schema(include_computed=True)
        for field in del_cols:
            schema = schema.remove(schema.get_field_index(field))
        # meta = meta[[x for x in schema.names]]
        table = pa.Table.from_pandas(meta, schema=schema)
        pq.write_table(table, source_path, compression="zstd")

        # Dump crossmatches to json
        crossmatch_path.write_text(json.dumps(self.crossmatches))

        # photometry
        df = (
            self.get_detections(min_snr=3.0)
            if trim_photometry
            else self.get_photometry()
        )

        if not df.empty:
            # Clip derived columns
            df = df[list(Observation.model_fields.keys())]
            table = pa.Table.from_pandas(df, schema=Observation.get_arrow_schema())
        else:
            table = Observation.get_arrow_schema().empty_table()
        pq.write_table(table, photometry_path, compression="zstd")

    @classmethod
    def from_parquet(
        cls,
        object_id: str,
        base_path: Path | str | None = None,
        resolve: bool = False,
    ) -> "Source":
        """
        Load a Source object from parquet files.

        :param object_id: Object ID
        :param base_path: Base path to parquet files
        :param resolve: Resolve the host and the TNS fields from the stored
            crossmatches, rather than taking the columns written at the time,
            which a later release may resolve differently
        :return: Source object
        """
        meta = pd.read_parquet(get_source_path(object_id, base_path))

        meta = meta.replace({np.nan: None})

        photometry_df = pd.read_parquet(get_photometry_path(object_id, base_path))
        crossmatches = json.loads(get_crossmatch_path(object_id, base_path).read_text())

        photometry = [
            Observation(**row) for row in photometry_df.to_dict(orient="records")
        ]

        row = meta.iloc[0].to_dict()
        fields = {k: v for k, v in row.items() if not k.startswith(HOST_PREFIX)}
        host = Host.from_flat_dict(row)

        if resolve and crossmatches:
            fields.update(get_tns_fields(crossmatches))
            host = Host.from_crossmatches(crossmatches)

        return cls(
            **fields,
            host=host,
            photometry=photometry,
            crossmatches=crossmatches,
        )

    # def to_archive(self):
    #     """
    #     Dump Source object to dictionary in archive format,
    #     with photometry as list of dictionaries
    #
    #     :return: Dictionary in archive format
    #     """
    #
    #     output_path = babamul_cache_dir / f"{self.objectid}.json"
    #     res = self.model_dump()
    #     with open(output_path, "w") as f:
    #         json.dump(res, f, indent=4)
    #
    def convert_to_ztfstyle(self) -> dict:
        """
        Convert Source object to ZTF-style dictionary,
        with candidate and previous candidates

        :return: ZTF-style dictionary (like Kowalski)
        """
        res = self.model_dump()

        # Flatten the host, so consumers see a flat candidate dict
        res.pop("host", None)
        res.update((self.host or Host()).to_flat_dict())

        cand = {key: val for key, val in res.items() if key not in ["photometry"]}
        res["candidate"] = cand
        res["objectId"] = self.objectid

        df = self.get_detections()

        df["fid"] = df["band"].map(FID_MAPPING).astype("Int8")
        df["filter"] = df["band"]

        match = df.iloc[-1]

        res["candidate"].update(match.to_dict())
        res["prv_candidates"] = df[:-1].to_dict(orient="records")

        return res
