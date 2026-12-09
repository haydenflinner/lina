test_run!(
    sqlite_wal_concurrent_ro_and_hard_denied_writes,
    r#"{
        use std::Path;
        use std::Sqlite;

        let dir = Path::mkdtemp("mimas-sqlite-wal-")!;
        let db_path = dir / "events.sqlite";

        // Writer opens RW, enables WAL mode, seeds schema + initial row
        let writer = Sqlite::open_rw(db_path)!;
        writer.exec_batch("
            PRAGMA journal_mode = WAL;
            CREATE TABLE events (
                id INTEGER PRIMARY KEY,
                topic TEXT NOT NULL,
                score REAL DEFAULT 1.0
            );
            CREATE INDEX idx_events_topic ON events(topic);
        ")!;
        let inserted = writer.exec("INSERT INTO events(topic, score) VALUES (?, ?)", ("boot", 1.5))!;

        // Concurrent RO reader opens the same WAL file via Path
        let reader = Sqlite::open(db_path)!;
        let count_before = reader.scalar("SELECT count(*) FROM events")!.int_or(-1);

        // Writer commits a second row while reader is open; reader sees it in WAL mode
        writer.exec("INSERT INTO events(topic, score) VALUES (:t, :s)", {t: "ready", s: "2.5"})!;
        let count_after = reader.scalar("SELECT count(*) FROM events")!.int_or(-1);

        // Hard-denial of writes on RO handle (exec, exec_batch, and DML via query)
        let denied_exec = reader.exec("DELETE FROM events") absolve |e| {
            if f"{e}".contains("read-only") { -1 } else { 0 }
        };
        let denied_batch = false;
        reader.exec_batch("DROP TABLE events") absolve |e| {
            denied_batch = f"{e}".contains("read-only");
        };
        let denied_query = false;
        let _ = reader.query("INSERT INTO events(topic) VALUES ('hack')") absolve |e| {
            denied_query = f"{e}".contains("readonly");
            []
        };

        // Read via string path also works; query_one returns row or null
        let reader_str = Sqlite::open(db_path.to_string())!;
        let row = reader_str.query_one("SELECT topic, score FROM events WHERE topic = ?", ["boot"])!;
        let boot_ok = if row == null {
            false
        } else {
            row["topic"]!.str_or("") == "boot" && row["score"]!.float_or(0.0) == 1.5
        };
        let miss = reader_str.query_one("SELECT topic FROM events WHERE topic = ?", ["nope"]) absolve |_| null;
        let miss_ok = miss == null;

        let ro_flag = reader.is_read_only() && !writer.is_read_only();
        let show_ok = f"{reader}".contains("Sqlite(ro,");

        reader.close();
        reader_str.close();
        writer.close();
        dir.remove()!;

        inserted == 1
            && count_before == 1
            && count_after == 2
            && denied_exec == -1
            && denied_batch
            && denied_query
            && boot_ok
            && miss_ok
            && ro_flag
            && show_ok
    }"# => "true"
);

test_run!(
    sqlite_schema_as_data_introspection,
    r#"{
        use std::Sqlite;

        let db = Sqlite::memory()!;
        db.exec_batch("
            CREATE TABLE authors (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE papers (
                id INTEGER PRIMARY KEY,
                author_id INTEGER NOT NULL REFERENCES authors(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                year INTEGER DEFAULT 2026
            );
            CREATE INDEX idx_papers_author_year ON papers(author_id, year);
            CREATE VIEW recent_papers AS SELECT title FROM papers WHERE year >= 2025;
        ")!;

        let tbls = db.tables()!;
        let tbl_names = tbls.each(|t| t.name);
        let view_kinds = tbls.where(|t| t.kind == "view").each(|t| t.name);

        let cols = db.schema("papers")!;
        let col_names = cols.each(|c| c.name);
        let pk_cols = cols.where(|c| c.pk > 0).each(|c| c.name);
        let year_dflt = cols.where(|c| c.name == "year").each(|c| c.dflt ?? "");

        let idxs = db.indexes("papers")!;
        let idx_cols = idxs
            .where(|ix| ix.name == "idx_papers_author_year")
            .each(|ix| ix.columns);

        let fks = db.foreign_keys("papers")!;
        let fk_ok = fks.len() == 1
            && fks[0].table == "authors"
            && fks[0].from == "author_id"
            && fks[0].to == "id"
            && fks[0].on_delete == "CASCADE";

        tbl_names == ["authors", "papers", "recent_papers"]
            && view_kinds == ["recent_papers"]
            && col_names == ["id", "author_id", "title", "year"]
            && pk_cols == ["id"]
            && year_dflt == ["2026"]
            && idx_cols.len() == 1
            && idx_cols[0] == ["author_id", "year"]
            && fk_ok
    }"# => "true"
);

test_run!(
    sqlite_fts5_json1_recursive_cte_windows_and_blobs,
    r#"{
        use std::Sqlite;
        use std::sqlite::SqlValue;
        use std::crypto;

        let db = Sqlite::memory()!;
        db.exec_batch("
            CREATE VIRTUAL TABLE docs_fts USING fts5(title, body);
            INSERT INTO docs_fts VALUES ('SQLite WAL', 'B-tree point lookups and FTS5 full-text search');
            INSERT INTO docs_fts VALUES ('DataFrames', 'Columnar scans over parquet tables');
            INSERT INTO docs_fts VALUES ('GeoPackage', 'SQLite R-Tree spatial queries with WAL reads');

            CREATE TABLE configs (id INTEGER PRIMARY KEY, meta TEXT);
            INSERT INTO configs VALUES (1, '{\"engine\":\"sqlite\",\"features\":[\"fts5\",\"json1\"],\"tier\":1}');
            INSERT INTO configs VALUES (2, '{\"engine\":\"parquet\",\"features\":[\"scan\"],\"tier\":2}');

            CREATE TABLE edges (src TEXT, dst TEXT);
            INSERT INTO edges VALUES ('root', 'a'), ('a', 'b'), ('b', 'c'), ('a', 'd');

            CREATE TABLE blobs (k TEXT PRIMARY KEY, payload BLOB);
        ")!;

        // 1. FTS5 full-text search
        let fts_hits = db.query(
            "SELECT title FROM docs_fts WHERE docs_fts MATCH ? ORDER BY rank",
            ["WAL"],
        )!.each(|r| r["title"]!.str_or(""));

        // 2. JSON1 extraction
        let json_engine = db.scalar(
            "SELECT json_extract(meta, '$.engine') FROM configs WHERE json_extract(meta, '$.tier') = ?",
            [1],
        )!.str_or("");
        let json_feat0 = db.scalar(
            "SELECT json_extract(meta, '$.features[0]') FROM configs WHERE id = 1",
        )!.str_or("");

        // 3. Recursive CTE graph traversal + window function
        let reachable = db.query("
            WITH RECURSIVE walk(node, depth) AS (
                SELECT 'root', 0
                UNION ALL
                SELECT e.dst, w.depth + 1
                FROM edges e JOIN walk w ON e.src = w.node
            )
            SELECT node, depth, ROW_NUMBER() OVER (ORDER BY depth, node) AS rn
            FROM walk
            ORDER BY rn
        ")!;
        let nodes = reachable.each(|r| {
            let n = r["node"]!.str_or("");
            let d = r["depth"]!.int_or(-1);
            f"{n}:{d}"
        });

        // 4. Raw BLOB roundtrip (including non-UTF8 bytes)
        let raw_b64 = crypto::base64_encode("hello-blob");
        db.exec("INSERT INTO blobs(k, payload) VALUES (?, ?)", ("k1", SqlValue::Blob(raw_b64)))!;
        let got_blob = db.scalar("SELECT payload FROM blobs WHERE k = ?", ["k1"])!;
        let blob_ok = got_blob.blob_or("") == raw_b64
            && (got_blob.blob_len() ?? -1) == 10
            && (got_blob.as_hex() ?? "") == "68656c6c6f2d626c6f62"
            && f"{got_blob}" == "<blob:10B>";

        // 5. Serialize -> Sqlite::from_bytes (read-only in-memory clone)
        let snapshot_b64 = db.to_bytes()!;
        let clone = Sqlite::from_bytes(snapshot_b64)!;
        let clone_count = clone.scalar("SELECT count(*) FROM edges")!.int_or(-1);
        let clone_ro = clone.is_read_only();
        let clone_denied = clone.exec("DELETE FROM edges") absolve |_| -1;

        fts_hits.len() == 2
            && fts_hits.contains("SQLite WAL")
            && fts_hits.contains("GeoPackage")
            && json_engine == "sqlite"
            && json_feat0 == "fts5"
            && nodes == ["root:0", "a:1", "b:2", "d:2", "c:3"]
            && blob_ok
            && clone_count == 4
            && clone_ro
            && clone_denied == -1
    }"# => "true"
);

test_run!(
    proto_decode_wire_and_nested_messages,
    r#"{
        use std::proto;

        // Hand-crafted protobuf wire bytes (hex):
        //   field 1 (varint, tag 0x08): 150 (0x96 0x01)
        //   field 2 (len-delim, tag 0x12): len=5, "nina!" (6e 69 6e 61 21)
        //   field 3 (fixed64, tag 0x19): f64 1.0 LE (00 00 00 00 00 00 f0 3f)
        //   field 4 (fixed32, tag 0x25): u32 42 LE (2a 00 00 00)
        //   field 5 (packed varints, tag 0x2a): len=3, [3, 270] -> 03 8e 02
        //   field 6 (nested msg, tag 0x32): len=4, { field 1 varint = 7, field 2 str = "x" } -> 08 07 12 01 78 (len=5)
        let hex = "08960112056e696e612119000000000000f03f252a0000002a03038e0232050807120178";
        let fields = proto::decode_wire_hex(hex)!;

        let f1_ok = fields[0].field == 1 && fields[0].kind == "varint" && (fields[0].int_val ?? 0) == 150;
        let f2_ok = fields[1].field == 2 && fields[1].kind == "bytes" && (fields[1].text ?? "") == "nina!";
        let f3_ok = fields[2].field == 3 && fields[2].kind == "fixed64" && (fields[2].float_val ?? 0.0) == 1.0;
        let f4_ok = fields[3].field == 4 && fields[3].kind == "fixed32" && (fields[3].int_val ?? 0) == 42;

        let packed_b64 = fields[4].bytes_b64 ?? "";
        let packed_explicit = proto::decode_packed_varints(packed_b64)!;
        let packed_auto = fields[4].packed_varints ?? [];

        // Recursively decode nested message in field 6 via decode_wire(b64)
        let nested = proto::decode_wire(fields[5].bytes_b64 ?? "")!;
        let nested_ok = nested.len() == 2
            && (nested[0].int_val ?? 0) == 7
            && (nested[1].text ?? "") == "x";

        fields.len() == 6
            && f1_ok
            && f2_ok
            && f3_ok
            && f4_ok
            && packed_explicit == [3, 270]
            && packed_auto == [3, 270]
            && nested_ok
    }"# => "true"
);

test_run!(
    archive_apkg_zip_zstd_to_sqlite_from_bytes,
    r#"{
        use std::Path;
        use std::Sqlite;
        use std::archive;
        use std::crypto;

        // Build an in-memory Anki-style SQLite DB, serialize it, zstd-compress it,
        // pack it inside a `.apkg` ZIP archive, then open & query it in pure Mimas!
        let src = Sqlite::memory()!;
        src.exec_batch("
            CREATE TABLE notes (id INTEGER PRIMARY KEY, front TEXT, back TEXT);
            INSERT INTO notes VALUES (1, 'B-tree', 'O(log N) point lookup');
            INSERT INTO notes VALUES (2, 'FTS5', 'Full-text inverted index');
        ")!;
        let db_b64 = src.to_bytes()!;
        let zst_b64 = archive::zstd_compress(db_b64, 3)!;
        let meta_b64 = crypto::base64_encode("{\"deck\":\"sqlite\"}");

        let dir = Path::mkdtemp("mimas-apkg-")!;
        let apkg = dir / "sample.apkg";
        archive::zip_write(apkg, {
            "collection.anki21b": zst_b64,
            "media": meta_b64,
        })!;

        let entries = archive::zip_list(apkg)!;
        let media_txt = archive::zip_read_text(apkg, "media")!;
        let compressed = archive::zip_read(apkg, "collection.anki21b")!;
        let raw_db_b64 = archive::zstd_decompress(compressed)!;
        let reopened = Sqlite::from_bytes(raw_db_b64)!;
        let fronts = reopened
            .query("SELECT front FROM notes ORDER BY id")!
            .each(|r| r["front"]!.str_or(""));

        reopened.close();
        src.close();
        dir.remove()!;

        entries == ["collection.anki21b", "media"]
            && media_txt == "{\"deck\":\"sqlite\"}"
            && fronts == ["B-tree", "FTS5"]
    }"# => "true"
);
