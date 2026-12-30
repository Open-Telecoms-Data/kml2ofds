"""Write an OFDS package into the 0.4 GeoPackage schema."""

from __future__ import annotations

import shutil
import sqlite3
import struct
from datetime import datetime, timezone
from pathlib import Path

from shapely.geometry import shape

# ponytail: vendored OFDS Studio 0.4 template; replace when the standard publishes a stable URL
_TEMPLATE = Path(__file__).with_name("network-schema.gpkg")

# JSON field for each related-tables mapping. Codelist relations store codes.
_RELATION_FIELDS = {
    "nodes_type": "type",
    "nodes_technologies": "technologies",
    "nodes_networkProviders": "networkProviders",
    "spans_networkProviders": "networkProviders",
    "spans_transmissionMedium": "transmissionMedium",
    "spans_deployment": "deployment",
    "spans_technologies": "technologies",
    "spans_wayleaves": "wayleaves",
    "spans_countries": "countries",
    "phases_funders": "funders",
    "contracts_relatedPhases": "relatedPhases",
    "organisations_roles": "roles",
}


def _ref_id(value) -> str | None:
    if isinstance(value, dict):
        value = value.get("id")
    if isinstance(value, str) and value:
        return value
    return None


def _path(entity: dict, column: str):
    current = entity
    for part in column.split("__"):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _scalar(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        name = value.get("name")
        return name if isinstance(name, str) and name else None
    if value == "":
        return None
    return value


def _geom(geojson_geom):
    if not isinstance(geojson_geom, dict):
        return None, None
    geom = shape(geojson_geom)
    # GP + version 0 + little-endian, no envelope + srs 4326 + WKB
    blob = b"GP\x00\x01" + struct.pack("<i", 4326) + geom.wkb
    return blob, geom.bounds


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class _Writer:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.columns = {}
        self.fks = {}
        self.codelists: dict[str, dict[str, int]] = {}

    def columns_of(self, table: str) -> list[str]:
        if table not in self.columns:
            self.columns[table] = [
                row[1]
                for row in self.conn.execute(f"PRAGMA table_info({_quote(table)})")
                if row[1] != "id"
            ]
        return self.columns[table]

    def fk_table(self, table: str, column: str) -> str | None:
        if table not in self.fks:
            self.fks[table] = {
                row[3]: row[2]
                for row in self.conn.execute(f"PRAGMA foreign_key_list({_quote(table)})")
            }
        return self.fks[table].get(column)

    def codelist_id(self, table: str, code: str) -> int:
        known = self.codelists.setdefault(table, {})
        if not known:
            for row_id, row_code in self.conn.execute(
                f"SELECT id, code FROM {_quote(table)}"
            ):
                if row_code:
                    known[row_code] = row_id
        if code not in known:
            cur = self.conn.execute(
                f"INSERT INTO {_quote(table)} (code, description) VALUES (?, ?)",
                (code, code),
            )
            known[code] = cur.lastrowid
        return known[code]

    def insert(self, table: str, values: dict) -> int:
        cols = self.columns_of(table)
        sql = (
            f"INSERT INTO {_quote(table)} ({', '.join(_quote(c) for c in cols)}) "
            f"VALUES ({', '.join('?' for _ in cols)})"
        )
        cur = self.conn.execute(sql, [values.get(c) for c in cols])
        return cur.lastrowid


def write_ofds_geopackage(package: dict, dest: str) -> None:
    """Copy the empty 0.4 template to dest and insert package rows."""
    shutil.copyfile(_TEMPLATE, dest)
    conn = sqlite3.connect(dest)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        writer = _Writer(conn)
        bounds = {"nodes": [], "spans": []}
        for network in package.get("networks") or []:
            _write_network(writer, network, bounds)
        _update_bounds(conn, bounds)
        conn.commit()
    finally:
        conn.close()


def _write_network(writer: _Writer, network: dict, bounds: dict) -> None:
    network_values = _row(writer, "networks", network, {})
    network_values["ofds_id"] = _ref_id(network)
    network_id = writer.insert("networks", network_values)

    org_ids: dict[str, int] = {}
    phase_ids: dict[str, int] = {}
    node_ids: dict[str, int] = {}
    span_ids: dict[str, int] = {}
    contract_ids: dict[str, int] = {}
    wayleave_ids: dict[str, int] = {}

    def org_pk(ref) -> int | None:
        oid = _ref_id(ref)
        if not oid:
            return None
        if oid not in org_ids:
            values = _row(writer, "organisations", ref if isinstance(ref, dict) else {"id": oid}, {})
            values["ofds_id"] = oid
            values["network_id"] = network_id
            org_ids[oid] = writer.insert("organisations", values)
        return org_ids[oid]

    for org in network.get("organisations") or []:
        org_pk(org)

    for phase in network.get("phases") or []:
        values = _row(writer, "phases", phase, {"network_id": network_id})
        values["ofds_id"] = _ref_id(phase)
        values["network_id"] = network_id
        pid = _ref_id(phase)
        phase_ids[pid or ""] = writer.insert("phases", values)

    lookups = {
        "network_id": lambda _value: network_id,
        "organisations": org_pk,
        "phases": lambda ref: phase_ids.get(_ref_id(ref) or ""),
        "nodes": lambda ref: node_ids.get(_ref_id(ref) or ""),
        "wayleaves": lambda ref: wayleave_ids.get(_ref_id(ref) or ""),
    }

    node_rows = []
    for node in network.get("nodes") or []:
        blob, box = _geom(node.get("location"))
        if box:
            bounds["nodes"].append(box)
        values = _row(writer, "nodes", node, lookups)
        values["geom"] = blob
        values["ofds_id"] = _ref_id(node)
        values["network_id"] = network_id
        # 0.3 packages still name this physicalInfrastructureProvider
        if values.get("transmissionMediumOwner") is None:
            values["transmissionMediumOwner"] = org_pk(
                node.get("physicalInfrastructureProvider")
            )
        node_pk = writer.insert("nodes", values)
        nid = _ref_id(node)
        if nid:
            node_ids[nid] = node_pk
        node_rows.append((node_pk, node))

    for span in network.get("spans") or []:
        blob, box = _geom(span.get("route"))
        if box:
            bounds["spans"].append(box)
        values = _row(writer, "spans", span, lookups)
        values["geom"] = blob
        values["ofds_id"] = _ref_id(span)
        values["network_id"] = network_id
        if values.get("transmissionMediumOwner") is None:
            values["transmissionMediumOwner"] = org_pk(
                span.get("physicalInfrastructureProvider")
            )
        span_pk = writer.insert("spans", values)
        sid = _ref_id(span)
        if sid:
            span_ids[sid] = span_pk

    for contract in network.get("contracts") or []:
        values = _row(writer, "contracts", contract, lookups)
        values["ofds_id"] = _ref_id(contract)
        values["network_id"] = network_id
        contract_pk = writer.insert("contracts", values)
        cid = _ref_id(contract)
        if cid:
            contract_ids[cid] = contract_pk
        for document in contract.get("documents") or []:
            doc = _row(writer, "contracts_documents", document, lookups)
            doc["network_id"] = network_id
            doc["contract_id"] = contract_pk
            writer.insert("contracts_documents", doc)

    for wayleave in network.get("wayleaves") or []:
        values = _row(writer, "wayleaves", wayleave, lookups)
        values["ofds_id"] = _ref_id(wayleave)
        values["network_id"] = network_id
        wid = _ref_id(wayleave)
        wayleave_ids[wid or ""] = writer.insert("wayleaves", values)

    for node_pk, node in node_rows:
        for connection in node.get("internationalConnections") or []:
            row = _row(writer, "nodes_internationalConnections", connection, lookups)
            row["network_id"] = network_id
            row["node_id"] = node_pk
            writer.insert("nodes_internationalConnections", row)

    id_maps = {
        "nodes": node_ids,
        "spans": span_ids,
        "phases": phase_ids,
        "organisations": org_ids,
        "contracts": contract_ids,
        "wayleaves": wayleave_ids,
    }
    entities = {
        "nodes": network.get("nodes") or [],
        "spans": network.get("spans") or [],
        "phases": network.get("phases") or [],
        "organisations": network.get("organisations") or [],
        "contracts": network.get("contracts") or [],
    }
    for base, related, relation, mapping in writer.conn.execute(
        """SELECT base_table_name, related_table_name, relation_type, mapping_table_name
           FROM gpkgext_relations"""
    ):
        field = _RELATION_FIELDS.get(relation)
        if not field:
            continue
        for entity in entities.get(base) or []:
            base_pk = id_maps.get(base, {}).get(_ref_id(entity) or "")
            if base_pk is None:
                continue
            for item in entity.get(field) or []:
                related_pk = _related_pk(writer, related, item, id_maps, org_pk, phase_ids)
                if related_pk is None:
                    continue
                writer.conn.execute(
                    f"INSERT INTO {_quote(mapping)} (base_id, related_id) VALUES (?, ?)",
                    (base_pk, related_pk),
                )


def _row(writer: _Writer, table: str, entity: dict, lookups: dict) -> dict:
    values = {}
    for column in writer.columns_of(table):
        if column in ("geom", "network_id", "node_id", "contract_id"):
            continue
        raw = entity.get("id") if column == "ofds_id" else _path(entity, column)
        fk = writer.fk_table(table, column)
        if column == "network_id" or fk == "networks":
            values[column] = lookups.get("network_id", lambda _v: None)(raw)
        elif fk == "organisations":
            values[column] = lookups["organisations"](raw) if raw else None
        elif fk in ("phases", "nodes", "wayleaves"):
            values[column] = lookups[fk](raw) if raw else None
        elif fk and fk.startswith("codelist_"):
            code = raw if isinstance(raw, str) else None
            values[column] = writer.codelist_id(fk, code) if code else None
        else:
            values[column] = _scalar(raw)
    return values


def _related_pk(writer, related, item, id_maps, org_pk, phase_ids):
    if related.startswith("codelist_"):
        code = item if isinstance(item, str) else _ref_id(item)
        return writer.codelist_id(related, code) if code else None
    if related == "organisations":
        return org_pk(item)
    if related == "phases":
        return phase_ids.get(_ref_id(item) or "")
    if related == "wayleaves":
        return id_maps["wayleaves"].get(_ref_id(item) or "")
    return None


def _update_bounds(conn: sqlite3.Connection, bounds: dict) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    for table, boxes in bounds.items():
        if not boxes:
            continue
        conn.execute(
            """UPDATE gpkg_contents
               SET min_x=?, min_y=?, max_x=?, max_y=?, last_change=?
               WHERE table_name=?""",
            (
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
                now,
                table,
            ),
        )
    conn.execute(
        "UPDATE gpkg_contents SET last_change=? WHERE table_name IN ('networks', 'organisations')",
        (now,),
    )
