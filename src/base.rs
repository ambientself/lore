//! `lore base build`: the shared org facts, built where a GitHub token lives (nightly CI, or a
//! developer's machine). Ports the `devex-repo-prefill` and `devex-tf-graph` fetchers and the
//! `repos`, `terraform` and `readmes` ingesters of the Python pipeline, with the same outputs.
//!
//! GitHub is reached only through the `gh` CLI, with the same calls the scripts made, so auth is
//! whatever `gh` has (a user login locally, `GH_TOKEN` from a GitHub App in CI). Each stage refuses
//! to write a partial result: a facts file that is confidently incomplete is worse than a stale one.

use crate::py::{clen, head, split_ws, strip};
use crate::store::{Writer, TRUST_MECHANICAL};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}

// ---- gh ----

pub struct GhOut {
    pub stdout: String,
    pub stderr: String,
    pub ok: bool,
}

fn gh_bin() -> String {
    std::env::var("LORE_GH").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "gh".into())
}

/// Runs `gh` with a deadline. A timeout reports failure, as Python's TimeoutExpired was caught.
pub fn gh(args: &[&str], timeout: Option<Duration>) -> GhOut {
    let child = Command::new(gh_bin()).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return GhOut { stdout: String::new(), stderr: format!("cannot run gh: {e}"), ok: false },
    };
    let mut so = child.stdout.take().unwrap();
    let mut se = child.stderr.take().unwrap();
    let ro = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = so.read_to_end(&mut b);
        b
    });
    let re_ = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = se.read_to_end(&mut b);
        b
    });
    let deadline = timeout.map(|t| Instant::now() + t);
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) => {}
            Err(_) => break None,
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let stdout = String::from_utf8_lossy(&ro.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&re_.join().unwrap_or_default()).into_owned();
    GhOut { stdout, stderr, ok: status.is_some_and(|s| s.success()) }
}

/// Python text-mode reads translate \r\n and lone \r to \n.
fn univ(s: &str) -> String {
    s.replace("\r\n", "\n").replace('\r', "\n")
}

/// `datetime.now().astimezone().isoformat(timespec="seconds")`.
pub fn local_iso() -> String {
    let out = Command::new("date").arg("+%Y-%m-%dT%H:%M:%S%z").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    if out.len() == 24 {
        format!("{}:{}", &out[..22], &out[22..])
    } else {
        out
    }
}

fn write_atomic(path: &Path, body: &str) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, body).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_names(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path).map(|t| t.lines().map(str::to_string).collect()).unwrap_or_default()
}

/// `sort -u | sed '/^$/d'` in the C locale.
fn sort_unique(v: Vec<String>) -> Vec<String> {
    v.into_iter().filter(|s| !s.is_empty()).collect::<BTreeSet<_>>().into_iter().collect()
}

// ---- repos.tsv ----

pub struct RepoOpts {
    pub org: String,
    pub topic: String,
    pub seed: Option<PathBuf>,
    pub chunk: usize,
    pub out: PathBuf,
}

const VALID_TYPES: [&str; 7] = ["service", "library", "website", "documentation", "terraform-module", "utility", "tool"];
const REPO_HEADER: [&str; 13] = ["repo", "catalog_info", "owner", "type", "lifecycle", "zone", "language", "default_branch", "archived", "last_push", "topics", "visibility", "issues"];
re!(CI_OWNER, r"(?m)^\s*owner:\s*(\S+)");
re!(CI_TYPE, r"(?m)^\s*type:\s*(\S+)");
re!(CI_LIFE, r"(?m)^\s*lifecycle:\s*(\S+)");
re!(CI_ZONE, r"contact/zone:\s*(\S+)");
re!(MISSING, r"Could not resolve to a Repository with the name '[^']*'");

fn grab(re: &Regex, text: &str) -> String {
    re.captures(text).map(|c| c[1].trim_matches(['"', '\'']).to_string()).unwrap_or_default()
}

fn repo_query(org: &str, names: &[String]) -> String {
    let mut q = String::from("query {\n");
    for (i, r) in names.iter().enumerate() {
        q += &format!("  r{i}: repository(owner:\"{org}\", name:\"{r}\") {{\n");
        q += "    name isArchived isPrivate visibility pushedAt description\n";
        q += "    primaryLanguage{name} defaultBranchRef{name}\n";
        q += "    repositoryTopics(first:30){nodes{topic{name}}}\n";
        q += "    ci: object(expression:\"HEAD:catalog-info.yaml\"){ ... on Blob { text } }\n";
        q += "  }\n";
    }
    q + "}\n"
}

fn usable(s: &str) -> Option<Map<String, Value>> {
    match serde_json::from_str::<Value>(s).ok()?.get("data")? {
        Value::Object(m) if !m.is_empty() => Some(m.clone()),
        _ => None,
    }
}

/// The repo rows, from resolved GraphQL nodes. Returns (rows, live, left_the_zone, gone).
pub fn render_repos(nodes: &[Value], topic: &str) -> (Vec<Vec<String>>, Vec<String>, Vec<String>, usize) {
    let (mut rows, mut live, mut untopic, mut gone) = (Vec::new(), Vec::new(), Vec::new(), 0);
    let s = |v: &Value| v.as_str().unwrap_or("").to_string();
    for v in nodes {
        if !crate::py::truthy(v) {
            gone += 1;
            continue;
        }
        let name = s(&v["name"]);
        let mut topics: Vec<String> = v["repositoryTopics"]["nodes"].as_array().map(|a| a.iter().map(|t| s(&t["topic"]["name"])).collect()).unwrap_or_default();
        topics.sort();
        if !topics.iter().any(|t| t == topic) {
            untopic.push(name);
            continue;
        }
        live.push(name.clone());
        let ci = s(&v["ci"]["text"]);
        let (owner, typ, life, zone) = (grab(&CI_OWNER, &ci), grab(&CI_TYPE, &ci), grab(&CI_LIFE, &ci), grab(&CI_ZONE, &ci));
        let mut issues: Vec<String> = Vec::new();
        if ci.is_empty() {
            issues.push("no-catalog-info".into());
        } else {
            if owner.is_empty() { issues.push("no-owner".into()); }
            if zone.is_empty() { issues.push("no-zone".into()); }
            if !typ.is_empty() && !VALID_TYPES.contains(&typ.as_str()) { issues.push(format!("invalid-type:{typ}")); }
            if typ.is_empty() { issues.push("no-type".into()); }
        }
        let archived = v["isArchived"].as_bool().unwrap_or(false) || crate::py::truthy(&v["isArchived"]);
        if archived { issues.push("archived".into()); }
        let dash = |x: String| if x.is_empty() { "-".to_string() } else { x };
        rows.push(vec![
            name,
            if ci.is_empty() { "no" } else { "yes" }.into(),
            dash(owner), dash(typ), dash(life), dash(zone),
            dash(s(&v["primaryLanguage"]["name"])),
            dash(s(&v["defaultBranchRef"]["name"])),
            if archived { "true" } else { "false" }.into(),
            dash(head(&s(&v["pushedAt"]), 10).to_string()),
            dash(topics.join(",")),
            dash(s(&v["visibility"])).to_lowercase(),
            dash(issues.join(",")),
        ]);
    }
    rows.sort_by(|a, b| a[0].cmp(&b[0]));
    (rows, live, untopic, gone)
}

pub fn build_repos(o: &RepoOpts) -> Result<String, String> {
    eprintln!("repos: building candidate set from search + org listing + seed");
    let mut cand: Vec<String> = Vec::new();
    let q = format!("q=org:{} topic:{}", o.org, o.topic);
    let r = gh(&["api", "-X", "GET", "search/repositories", "-f", &q, "-f", "per_page=100", "--paginate", "--jq", ".items[].name"], None);
    if !r.ok { eprintln!("repos: WARN search API failed; continuing on the other sources"); }
    cand.extend(r.stdout.lines().map(str::to_string));
    let jq = format!(".[] | select(.repositoryTopics != null) | select([.repositoryTopics[].name] | index(\"{}\")) | .name", o.topic);
    let r = gh(&["repo", "list", &o.org, "--limit", "5000", "--json", "name,repositoryTopics", "--jq", &jq], None);
    if !r.ok { eprintln!("repos: WARN org listing failed; continuing on the other sources"); }
    cand.extend(r.stdout.lines().map(str::to_string));
    if let Some(seed) = &o.seed {
        cand.extend(read_names(seed));
    }
    let cand = sort_unique(cand);
    if cand.is_empty() {
        return Err("no candidates; refusing to proceed".into());
    }
    eprintln!("repos: {} candidates to verify", cand.len());
    let mut nodes: Vec<Value> = Vec::new();
    for (ci, part) in cand.chunks(o.chunk.max(1)).enumerate() {
        let ci = ci + 1;
        let query = format!("query={}", repo_query(&o.org, part));
        let run = || gh(&["api", "graphql", "-f", &query], None);
        let mut r = run();
        let mut data = usable(&r.stdout);
        if data.is_none() {
            eprintln!("repos: WARN chunk {ci} unusable ({}); retrying once", head(&r.stderr.replace('\n', " "), 140));
            std::thread::sleep(Duration::from_secs(3));
            r = run();
            data = usable(&r.stdout);
        }
        let Some(data) = data else { return Err(format!("chunk {ci} failed twice; refusing to write a partial facts file")) };
        let missing: Vec<&str> = MISSING.find_iter(&r.stderr).map(|m| m.as_str().rsplit_once(" '").map(|x| x.1.trim_end_matches('\'')).unwrap_or("")).collect();
        if !missing.is_empty() {
            eprintln!("repos:   chunk {ci} unresolvable (deleted or renamed): {}", missing.join(" "));
        }
        nodes.extend(data.into_iter().map(|(_, v)| v));
    }
    let (rows, _live, untopic, gone) = render_repos(&nodes, &o.topic);
    let mut out = String::new();
    out += "# generated by lore base build; do not hand-edit\n";
    out += &format!("# generated_at\t{}\n# topic\t{}\n# repos\t{}\n", local_iso(), o.topic, rows.len());
    out += &(REPO_HEADER.join("\t") + "\n");
    for r in &rows {
        out += &(r.join("\t") + "\n");
    }
    let path = o.out.join("repos.tsv");
    write_atomic(&path, &out)?;
    let n = |k: &str| rows.iter().filter(|r| r[12].contains(k)).count();
    let mut msg = format!(
        "repos: wrote {}\nrepos:   live={}  left-the-zone={}  unresolvable={}\nrepos:   no-catalog-info={} no-owner={} no-zone={} invalid-type={} no-type={} archived={}",
        path.display(), rows.len(), untopic.len(), gone, n("no-catalog-info"), n("no-owner"), n("no-zone"), n("invalid-type"), n("no-type"), n("archived")
    );
    if !untopic.is_empty() {
        let mut u = untopic.clone();
        u.sort();
        msg += &format!("\nrepos:   left the zone: {}", u.join(", "));
    }
    Ok(msg)
}

// ---- tf-consumers.tsv, tf-modules.tsv ----

pub struct TfOpts {
    pub org: String,
    pub out: PathBuf,
    pub state: PathBuf,
    pub repos_file: Option<PathBuf>,
    pub seed: Option<PathBuf>,
    pub ttl_days: u64,
    pub jobs: usize,
    pub sleep: f64,
    pub batch: usize,
    pub fetch_sleep: f64,
    pub min_pct: usize,
    pub max_unscanned_pct: usize,
    pub headroom: i64,
}

re!(BLOCK, r#"module\s+"([^"]+)"\s*\{"#);
re!(ATTR_SOURCE, r#"(?m)^\s*source\s*=\s*"([^"]*)""#);
re!(ATTR_VERSION, r#"(?m)^\s*version\s*=\s*"([^"]*)""#);
re!(REF, r"[?&]ref=([^&]+)\z");
re!(GIT_TARGET, r"(?:github\.com[:/])([^/]+)/([^/\s]+?)(?:\.git)?\n?\z");
re!(REGISTRY, r"^[\w.-]+/[\w.-]+/[\w.-]+\n?\z");
re!(TAG, r"^(?P<prefix>.*?)v?(?P<ver>\d+(?:\.\d+){1,2})(?P<pre>[-+].*)?\n?\z");

fn block_body(text: &str, start: usize) -> &str {
    let Some(i) = text[start..].find('{').map(|x| x + start) else { return "" };
    let mut depth = 0i64;
    for (j, c) in text[i..].char_indices() {
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return &text[i + 1..i + j];
            }
        }
    }
    &text[i + 1..]
}

/// (kind, target, subdir, ref) for every spelling of a module source seen in the org.
fn normalize(src: Option<&str>) -> (String, String, String, String) {
    let Some(src) = src else { return ("computed".into(), String::new(), String::new(), String::new()) };
    let mut s = strip(src).to_string();
    if s.starts_with("./") || s.starts_with("../") {
        return ("local".into(), s, String::new(), String::new());
    }
    let mut rf = String::new();
    if let Some(m) = REF.captures(&s) {
        rf = m[1].to_string();
        s.truncate(m.get(0).unwrap().start());
    }
    if let Some(r) = rf.strip_prefix("tags/") {
        rf = r.to_string();
    }
    let mut sub = String::new();
    if let Some((h, t)) = s.split_once("//") {
        if !(h.ends_with("http:") || h.ends_with("https:")) {
            sub = t.to_string();
            s = h.to_string();
        }
    }
    let s = s.strip_prefix("git::").map(str::to_string).unwrap_or(s);
    if let Some(m) = GIT_TARGET.captures(&s) {
        return ("git".into(), format!("{}/{}", &m[1], &m[2]), sub, rf);
    }
    if REGISTRY.is_match(&s) {
        return ("registry".into(), s, sub, rf);
    }
    ("other".into(), s, sub, rf)
}

pub struct TfRow {
    consumer: String,
    root: String,
    file: String,
    block: String,
    raw_source: String,
    kind: String,
    target: String,
    subdir: String,
    rf: String,
    line: usize,
}

pub fn parse_tf(files: &[(String, String, String)]) -> Vec<TfRow> {
    let mut rows = Vec::new();
    for (repo, path, text) in files {
        let text = univ(text);
        // os.path.dirname(path) or "."
        let root = match path.rfind('/') {
            Some(i) => {
                let d = &path[..=i];
                let t = d.trim_end_matches('/');
                if t.is_empty() { d.to_string() } else { t.to_string() }
            }
            None => ".".to_string(),
        };
        for m in BLOCK.captures_iter(&text) {
            let whole = m.get(0).unwrap();
            let body = block_body(&text, whole.end() - 1);
            let src = ATTR_SOURCE.captures(body).map(|c| c[1].to_string());
            let ver = ATTR_VERSION.captures(body).map(|c| c[1].to_string());
            let (mut kind, target, sub, rf) = normalize(src.as_deref());
            if src.as_deref().is_some_and(|s| strip(s).starts_with("${")) {
                kind = "computed".into();
            }
            rows.push(TfRow {
                consumer: repo.clone(),
                root: root.clone(),
                file: path.clone(),
                block: m[1].to_string(),
                raw_source: src.unwrap_or_default(),
                kind,
                target,
                subdir: sub,
                rf: if rf.is_empty() { ver.unwrap_or_default() } else { rf },
                line: text[..whole.start()].matches('\n').count() + 1,
            });
        }
    }
    rows
}

/// Highest version among the tags, not GitHub's name order. Plain or v-prefixed tags win over
/// prefixed ones; a repo with only prefixed tags uses the prefix of its first tag.
pub fn pick_latest(names: &[&str]) -> String {
    let mut groups: BTreeMap<String, Vec<(bool, Vec<u64>, String)>> = BTreeMap::new();
    let mut first: Option<String> = None;
    for n in names {
        if let Some(m) = TAG.captures(n) {
            let key: Vec<u64> = m["ver"].split('.').map(|x| x.parse().unwrap_or(0)).collect();
            let prefix = m["prefix"].to_string();
            first.get_or_insert_with(|| prefix.clone());
            groups.entry(prefix).or_default().push((m.name("pre").is_none(), key, n.to_string()));
        }
    }
    let Some(first) = first else { return names.first().map(|s| s.to_string()).unwrap_or_else(|| "-".into()) };
    let g = if groups.contains_key("") { &groups[""] } else { &groups[&first] };
    g.iter().max().unwrap().2.clone()
}

fn norm_ver(v: &str) -> String {
    strip(&v.trim_start_matches('v').replace("tags/", "")).to_string()
}

pub fn render_tf(rows: &[TfRow], latest: &HashMap<String, String>, org: &str, stamp: &str) -> (String, String) {
    let lat = |t: &str| latest.get(t).cloned().unwrap_or_else(|| "-".into());
    let mut sorted: Vec<&TfRow> = rows.iter().collect();
    sorted.sort_by(|a, b| (&a.consumer, &a.root, &a.block).cmp(&(&b.consumer, &b.root, &b.block)));
    let mut c = format!("# generated by lore base build; do not hand-edit\n# generated_at\t{stamp}\n# rows\t{}\n", rows.len());
    c += "consumer\troot\tfile\tline\tblock\tkind\ttarget\tsubdir\tref\tlatest\tbehind\traw_source\n";
    for r in sorted {
        let l = lat(&r.target);
        let behind = if r.kind == "git" && l != "-" && !r.rf.is_empty() {
            if norm_ver(&r.rf) != norm_ver(&l) { "yes" } else { "no" }
        } else {
            ""
        };
        c += &[r.consumer.as_str(), &r.root, &r.file, &r.line.to_string(), &r.block, &r.kind, &r.target, &r.subdir, &r.rf, &l, behind, &r.raw_source].join("\t");
        c += "\n";
    }
    struct Agg {
        consumers: BTreeSet<String>,
        roots: usize,
        refs: Vec<(String, usize)>,
    }
    let mut by: BTreeMap<String, Agg> = BTreeMap::new();
    let pre = format!("{org}/");
    for r in rows {
        if r.kind != "git" || !r.target.starts_with(&pre) {
            continue;
        }
        let b = by.entry(r.target.clone()).or_insert(Agg { consumers: BTreeSet::new(), roots: 0, refs: Vec::new() });
        b.consumers.insert(r.consumer.clone());
        b.roots += 1;
        if !r.rf.is_empty() {
            match b.refs.iter_mut().find(|(v, _)| *v == r.rf) {
                Some(x) => x.1 += 1,
                None => b.refs.push((r.rf.clone(), 1)),
            }
        }
    }
    let mut m = format!("# generated by lore base build; do not hand-edit\n# generated_at\t{stamp}\n# modules\t{}\n", by.len());
    m += "module\tlatest\tconsumer_repos\tcall_sites\tdistinct_refs\tstale_call_sites\trefs_in_use\n";
    for (t, b) in &by {
        let l = lat(t);
        let stale: usize = b.refs.iter().filter(|(v, _)| norm_ver(v) != norm_ver(&l)).map(|(_, c)| c).sum();
        let mut refs = b.refs.clone();
        refs.sort_by(|a, b| b.1.cmp(&a.1));
        let used: Vec<String> = refs.iter().map(|(v, c)| format!("{v}({c})")).collect();
        m += &[t.as_str(), &l, &b.consumers.len().to_string(), &b.roots.to_string(), &b.refs.len().to_string(), &stale.to_string(), &used.join(",")].join("\t");
        m += "\n";
    }
    (c, m)
}

fn rate_limit() -> Result<(i64, i64), String> {
    let r = gh(&["api", "rate_limit"], None);
    if !r.ok {
        return Err("cannot reach the GitHub API (network, or a bad token); check `gh auth status`".into());
    }
    let v: Value = serde_json::from_str(&r.stdout).map_err(|_| "unreadable rate_limit reply".to_string())?;
    Ok((v["resources"]["core"]["remaining"].as_i64().unwrap_or(0), v["resources"]["core"]["reset"].as_i64().unwrap_or(0)))
}

/// One recursive tree call per repo, in parallel. Returns (repo, path) for every .tf file, and
/// the repos that could not be scanned.
fn scan_trees(org: &str, repos: &[String], jobs: usize, sleep: f64) -> (Vec<(String, String)>, Vec<String>) {
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<Vec<String>, ()>>>> = Mutex::new(vec![None; repos.len()]);
    std::thread::scope(|sc| {
        for _ in 0..jobs.max(1) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= repos.len() {
                    break;
                }
                let url = format!("repos/{org}/{}/git/trees/HEAD?recursive=1", repos[i]);
                let mut res = Err(());
                for n in 1..=4u64 {
                    let r = gh(&["api", &url, "--jq", r#".tree[]? | select(.type=="blob") | select(.path|endswith(".tf")) | .path"#], None);
                    if r.ok {
                        res = Ok(r.stdout.trim_end_matches('\n').split('\n').filter(|p| p.ends_with(".tf") && !p.contains(['{', '}', '"'])).map(str::to_string).collect());
                        break;
                    }
                    std::thread::sleep(Duration::from_secs(n * 5));
                }
                std::thread::sleep(Duration::from_secs_f64(sleep));
                results.lock().unwrap()[i] = Some(res);
            });
        }
    });
    let mut files = Vec::new();
    let mut unscanned = Vec::new();
    for (i, r) in results.into_inner().unwrap().into_iter().enumerate() {
        match r {
            Some(Ok(paths)) => files.extend(paths.into_iter().map(|p| (repos[i].clone(), p))),
            _ => unscanned.push(repos[i].clone()),
        }
    }
    (files, unscanned)
}

fn gql_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// .tf contents in aliased GraphQL batches. Returns (repo, path, text) in fetch order, with the
/// Python fetcher's quirk kept: two paths that flatten to the same file name share the later text.
fn fetch_blobs(org: &str, files: &[(String, String)], per: usize, sleep: f64) -> (Vec<(String, String, String)>, usize) {
    let mut by_repo: Vec<(String, Vec<String>)> = Vec::new();
    let mut pos: HashMap<String, usize> = HashMap::new();
    for (r, p) in files {
        if r.is_empty() || p.is_empty() {
            continue;
        }
        let i = *pos.entry(r.clone()).or_insert_with(|| {
            by_repo.push((r.clone(), Vec::new()));
            by_repo.len() - 1
        });
        by_repo[i].1.push(p.clone());
    }
    let batches: Vec<(&String, &[String])> = by_repo.iter().flat_map(|(r, ps)| ps.chunks(per.max(1)).map(move |c| (r, c))).collect();
    let mut index: Vec<(String, String, String)> = Vec::new();
    let mut blobs: HashMap<String, String> = HashMap::new();
    let (mut got, mut fail) = (0usize, 0usize);
    for (bi, (repo, paths)) in batches.iter().enumerate() {
        let mut q = vec!["query {".to_string(), format!("  r: repository(owner:\"{}\", name:\"{}\") {{", gql_escape(org), gql_escape(repo))];
        for (j, p) in paths.iter().enumerate() {
            q.push(format!("    f{j}: object(expression:\"HEAD:{}\") {{ ... on Blob {{ text }} }}", gql_escape(p)));
        }
        q.push("  }".into());
        q.push("}".into());
        let query = format!("query={}", q.join("\n"));
        let mut out: Option<Value> = None;
        for attempt in 1..=3u64 {
            let r = gh(&["api", "graphql", "-f", &query], None);
            if !r.stdout.trim().is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(&r.stdout) {
                    out = Some(v);
                    break;
                }
            }
            std::thread::sleep(Duration::from_secs(5 * attempt));
        }
        let node = out.as_ref().map(|o| &o["data"]["r"]).filter(|n| crate::py::truthy(n));
        let Some(node) = node else {
            fail += paths.len();
            continue;
        };
        for (j, p) in paths.iter().enumerate() {
            let text = node.get(format!("f{j}")).filter(|b| b.is_object()).and_then(|b| b.get("text")).and_then(Value::as_str).unwrap_or("");
            if text.is_empty() {
                fail += 1;
                continue;
            }
            let safe = format!("{repo}/{p}").replace('/', "_");
            blobs.insert(safe.clone(), text.to_string());
            index.push(((*repo).clone(), p.clone(), safe));
            got += 1;
        }
        if (bi + 1) % 25 == 0 {
            eprintln!("tf:   batch {}/{}  got={got} fail={fail}", bi + 1, batches.len());
        }
        std::thread::sleep(Duration::from_secs_f64(sleep));
    }
    let files = index.into_iter().map(|(r, p, safe)| (r, p, blobs[&safe].clone())).collect();
    (files, got)
}

pub fn build_tf(o: &TfOpts) -> Result<String, String> {
    let (rest_remain, rest_reset) = rate_limit()?;
    let scoped = o.repos_file.is_some();
    let repos: Vec<String> = match &o.repos_file {
        Some(f) => sort_unique(read_names(f)),
        None => {
            let r = gh(&["repo", "list", &o.org, "--limit", "5000", "--json", "name,isArchived", "--jq", ".[] | select(.isArchived|not) | .name"], None);
            if !r.ok {
                return Err("cannot list the org's repos".into());
            }
            let mut v: Vec<String> = r.stdout.lines().map(str::to_string).collect();
            if let Some(s) = &o.seed {
                v.extend(read_names(s));
            }
            sort_unique(v)
        }
    };
    eprintln!("tf: {} repos to consider", repos.len());
    let cache = o.state.join("tf-tree-cache.tsv");
    let fresh = !scoped
        && std::fs::metadata(&cache).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age.as_secs() / 86400 < o.ttl_days);
    let files: Vec<(String, String)> = if fresh {
        let f: Vec<(String, String)> = std::fs::read_to_string(&cache).unwrap_or_default().lines().filter_map(|l| l.split_once('\t').map(|(a, b)| (a.to_string(), b.to_string()))).collect();
        eprintln!("tf: reusing the tree cache ({} files); --tree-ttl 0 forces a rescan", f.len());
        f
    } else {
        let need = repos.len() as i64;
        if rest_remain < need + o.headroom {
            let wait = (rest_reset - now_secs()).max(0);
            return Err(format!("REST budget too low for a tree scan: need ~{need} + {} headroom, have {rest_remain}; resets in {}m. Wait, or scope with --tf-repos", o.headroom, wait / 60));
        }
        eprintln!("tf: scanning trees with {} workers (the slow part)", o.jobs);
        let (files, unscanned) = scan_trees(&o.org, &repos, o.jobs, o.sleep);
        if unscanned.len() > repos.len() * o.max_unscanned_pct / 100 {
            return Err(format!("{} of {} repos could not be scanned (max {}%); not caching a partial scan. First: {}", unscanned.len(), repos.len(), o.max_unscanned_pct, unscanned.iter().take(3).cloned().collect::<Vec<_>>().join(" ")));
        }
        if !unscanned.is_empty() {
            eprintln!("tf: {} repos unscanned (within the {}% tolerance)", unscanned.len(), o.max_unscanned_pct);
        }
        if !scoped {
            write_atomic(&cache, &files.iter().map(|(r, p)| format!("{r}\t{p}\n")).collect::<String>())?;
        }
        files
    };
    let want = files.len();
    eprintln!("tf: fetching {want} files in GraphQL batches");
    let (blobs, got) = fetch_blobs(&o.org, &files, o.batch, o.fetch_sleep);
    eprintln!("tf: fetched {got} of {want} files");
    if got == 0 || got < want * o.min_pct / 100 {
        return Err(format!("fetched {got} of {want} (need {}%); refusing to write a partial graph", o.min_pct));
    }
    let rows = parse_tf(&blobs);
    let pre = format!("{}/", o.org);
    let targets: BTreeSet<&str> = rows.iter().filter(|r| r.kind == "git" && r.target.starts_with(&pre)).map(|r| r.target.as_str()).collect();
    let mut latest = HashMap::new();
    for t in targets {
        let url = format!("repos/{t}/tags?per_page=100");
        let r = gh(&["api", "--paginate", &url, "--jq", ".[].name"], Some(Duration::from_secs(120)));
        latest.insert(t.to_string(), if r.ok { pick_latest(&split_ws(&r.stdout)) } else { "-".into() });
    }
    let (c, m) = render_tf(&rows, &latest, &o.org, &local_iso());
    write_atomic(&o.out.join("tf-consumers.tsv"), &c)?;
    write_atomic(&o.out.join("tf-modules.tsv"), &m)?;
    let consumers: BTreeSet<&str> = rows.iter().map(|r| r.consumer.as_str()).collect();
    let roots: BTreeSet<(&str, &str)> = rows.iter().map(|r| (r.consumer.as_str(), r.root.as_str())).collect();
    Ok(format!("tf: {} module calls across {} repos / {} roots; {} {} modules consumed; wrote {}", rows.len(), consumers.len(), roots.len(), latest.len(), o.org, o.out.display()))
}

fn now_secs() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64
}

// ---- ingest ----

type Row = HashMap<String, String>;

/// A facts TSV: `#` preamble (metadata), a header row, then rows.
pub fn read_tsv(path: &Path) -> Result<(HashMap<String, String>, Vec<Row>), String> {
    let text = univ(&String::from_utf8(std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?).map_err(|_| format!("{} is not UTF-8", path.display()))?);
    let mut meta = HashMap::new();
    let mut header: Option<Vec<String>> = None;
    let mut rows = Vec::new();
    for line in text.split_inclusive('\n') {
        let line = line.strip_suffix('\n').unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if let Some((k, v)) = strip(line.trim_start_matches('#')).split_once('\t') {
                meta.insert(strip(k).to_string(), strip(v).to_string());
            }
            continue;
        }
        let fields: Vec<String> = line.split('\t').map(str::to_string).collect();
        match &header {
            None => header = Some(fields),
            Some(h) => rows.push(h.iter().cloned().zip(fields).collect()),
        }
    }
    Ok((meta, rows))
}

fn blank(v: Option<&String>) -> bool {
    v.is_none_or(|s| matches!(strip(s), "" | "-" | "none" | "null"))
}

fn get<'a>(row: &'a Row, k: &str) -> &'a str {
    row.get(k).map(String::as_str).unwrap_or("")
}

const REPO_ATTRS: [&str; 9] = ["catalog_info", "type", "lifecycle", "language", "default_branch", "archived", "last_push", "visibility", "issues"];

pub fn ingest_repos(w: &Writer, path: &Path) -> Result<Vec<(&'static str, String)>, String> {
    let e = |x: rusqlite::Error| x.to_string();
    let (meta, rows) = read_tsv(path)?;
    let generated = meta.get("generated_at").cloned().unwrap_or_default();
    w.register_source("github-repos", "github", &path.to_string_lossy(), &generated, rows.len() as i64).map_err(e)?;
    let (mut repos, mut rels) = (0, 0);
    let (mut teams, mut zones) = (BTreeSet::new(), BTreeSet::new());
    for row in &rows {
        let name = strip(get(row, "repo"));
        if name.is_empty() {
            continue;
        }
        let mut attrs = Map::new();
        for c in REPO_ATTRS {
            if !blank(row.get(c)) {
                attrs.insert(c.into(), json!(get(row, c)));
            }
        }
        let topics: Vec<&str> = get(row, "topics").split(',').filter(|t| !strip(t).is_empty()).collect();
        if !topics.is_empty() {
            attrs.insert("topics".into(), json!(topics));
        }
        attrs.insert("has_catalog_issue".into(), json!(!blank(row.get("issues"))));
        let rid = w.upsert_entity("repo", name, name, &attrs, "github-repos", TRUST_MECHANICAL).map_err(e)?;
        repos += 1;
        for (col, kind, rel, set) in [("owner", "team", "owned_by", &mut teams), ("zone", "zone", "in_zone", &mut zones)] {
            let v = strip(get(row, col)).to_string();
            if !blank(Some(&v)) {
                let id = w.upsert_entity(kind, &v, &v, &Map::new(), "github-repos", TRUST_MECHANICAL).map_err(e)?;
                w.upsert_relation(&rid, &id, rel, &json!({}), "github-repos").map_err(e)?;
                rels += 1;
                set.insert(v);
            }
        }
    }
    Ok(vec![("repos", repos.to_string()), ("teams", teams.len().to_string()), ("zones", zones.len().to_string()), ("relations", rels.to_string()), ("generated_at", generated)])
}

pub fn ingest_terraform(w: &Writer, path: &Path, org: &str) -> Result<Vec<(&'static str, String)>, String> {
    let e = |x: rusqlite::Error| x.to_string();
    let src = "terraform-consumers";
    let (meta, rows) = read_tsv(path)?;
    let generated = meta.get("generated_at").cloned().unwrap_or_default();
    w.register_source(src, "terraform", &path.to_string_lossy(), &generated, rows.len() as i64).map_err(e)?;
    let pre = format!("{org}/");
    let (mut rels, mut skipped, mut behind_n) = (0, 0, 0);
    let (mut roots, mut modules, mut consumers) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for row in &rows {
        let consumer = strip(get(row, "consumer"));
        let root = strip(get(row, "root"));
        if consumer.is_empty() || root.is_empty() {
            continue;
        }
        let repo_id = w.upsert_entity("repo", consumer, consumer, &Map::new(), src, TRUST_MECHANICAL).map_err(e)?;
        consumers.insert(consumer.to_string());
        let root_key = format!("{consumer}:{root}");
        let mut ra = Map::new();
        ra.insert("repo".into(), json!(consumer));
        ra.insert("path".into(), json!(root));
        let root_id = w.upsert_entity("tf_root", &root_key, root, &ra, src, TRUST_MECHANICAL).map_err(e)?;
        roots.insert(root_key);
        w.upsert_relation(&repo_id, &root_id, "declares", &json!({}), src).map_err(e)?;
        let kind = strip(get(row, "kind"));
        let target = strip(get(row, "target"));
        let module_id = if target.is_empty() || matches!(kind, "computed" | "local" | "other") {
            None
        } else if kind == "git" && target.starts_with(&pre) {
            let r = &target[pre.len()..];
            Some(w.upsert_entity("repo", r, r, &Map::new(), src, TRUST_MECHANICAL).map_err(e)?)
        } else {
            let mut a = Map::new();
            a.insert("kind".into(), json!(kind));
            Some(w.upsert_entity("tf_module", target, target, &a, src, TRUST_MECHANICAL).map_err(e)?)
        };
        let Some(module_id) = module_id else {
            skipped += 1;
            continue;
        };
        modules.insert(module_id.clone());
        let behind = strip(get(row, "behind")).to_lowercase() == "yes";
        if behind {
            behind_n += 1;
        }
        let attrs = json!({"ref": get(row, "ref"), "latest": get(row, "latest"), "behind": behind, "block": get(row, "block"), "file": get(row, "file"), "line": get(row, "line")});
        let site = format!("{}:{}", get(row, "file"), get(row, "line"));
        w.upsert_relation_d(&root_id, &module_id, "consumes", &attrs, src, TRUST_MECHANICAL, &site).map_err(e)?;
        rels += 2;
    }
    Ok(vec![
        ("rows", rows.len().to_string()),
        ("roots", roots.len().to_string()),
        ("modules", modules.len().to_string()),
        ("consumers", consumers.len().to_string()),
        ("relations", rels.to_string()),
        ("skipped_targets", skipped.to_string()),
        ("behind", behind_n.to_string()),
        ("generated_at", generated),
    ])
}

// ---- READMEs ----

re!(AGENT_DIRECTED, r"(?i)\b(ai agent|automation engine|you are an? (ai|agent|assistant)|instructions? for (the )?(ai|agent|bot))\b");
re!(TFDOCS, r"(?is)<!--\s*BEGIN_TF_DOCS\s*-->.*?<!--\s*END_TF_DOCS\s*-->");
re!(BLANKS, r"\n{3,}");

fn clean_body(text: &str) -> String {
    let b = TFDOCS.replace_all(text, "_(terraform-docs generated table omitted)_");
    strip(&BLANKS.replace_all(&b, "\n\n")).to_string()
}

/// Every repo the store knows, biggest blast radius first.
pub fn repos_from_store(w: &Writer) -> rusqlite::Result<Vec<String>> {
    let mut st = w.db.prepare(
        "SELECT e.key FROM entities e LEFT JOIN relations r ON r.dst_id = e.id AND r.rel_type = 'consumes' \
         WHERE e.kind = 'repo' GROUP BY e.key ORDER BY COUNT(DISTINCT r.src_id) DESC, e.key",
    )?;
    let v = st.query_map([], |r| r.get(0))?.collect();
    v
}

pub fn ingest_readmes(w: &Writer, repos: &[String], org: &str) -> Result<Vec<(&'static str, usize)>, String> {
    let e = |x: rusqlite::Error| x.to_string();
    let src = "repo-readmes";
    w.register_source(src, "github", &format!("https://github.com/{org}"), "", 0).map_err(e)?;
    let keys = ["repos", "with_readme", "no_readme", "failed", "chunks", "rechunked", "unchanged", "agent_directed"];
    let mut c: HashMap<&str, usize> = keys.iter().map(|k| (*k, 0)).collect();
    for repo in repos {
        let repo = strip(repo);
        if repo.is_empty() {
            continue;
        }
        *c.get_mut("repos").unwrap() += 1;
        if c["repos"] % 25 == 0 {
            eprintln!("  [{:>4}] {repo}", c["repos"]);
        }
        let r = gh(&["api", &format!("repos/{org}/{repo}/readme"), "-H", "Accept: application/vnd.github.raw"], Some(Duration::from_secs(60)));
        let raw = if r.ok {
            Some(univ(&r.stdout))
        } else if r.stderr.contains("404") || r.stderr.contains("Not Found") {
            None
        } else {
            *c.get_mut("failed").unwrap() += 1;
            eprintln!("  [{:>4}] FAILED {repo}: {}", c["repos"], head(strip(&r.stderr), 70));
            continue;
        };
        let eid = w.upsert_entity("repo", repo, repo, &Map::new(), src, TRUST_MECHANICAL).map_err(e)?;
        let Some(raw) = raw else {
            let mut a = Map::new();
            a.insert("has_readme".into(), json!(false));
            w.upsert_entity("repo", repo, repo, &a, src, TRUST_MECHANICAL).map_err(e)?;
            *c.get_mut("no_readme").unwrap() += 1;
            continue;
        };
        let body = clean_body(&raw);
        let flagged = AGENT_DIRECTED.is_match(&body);
        if flagged {
            *c.get_mut("agent_directed").unwrap() += 1;
        }
        let mut a = Map::new();
        a.insert("has_readme".into(), json!(true));
        a.insert("readme_chars".into(), json!(clen(&body)));
        a.insert("contains_agent_directed_text".into(), json!(flagged));
        w.upsert_entity("repo", repo, repo, &a, src, TRUST_MECHANICAL).map_err(e)?;
        *c.get_mut("with_readme").unwrap() += 1;
        if body.is_empty() {
            continue;
        }
        let (n, rechunked) = w.upsert_document(&format!("readme:{repo}"), &eid, &format!("{repo} README"), &format!("https://github.com/{org}/{repo}"), &body, TRUST_MECHANICAL, src).map_err(e)?;
        *c.get_mut("chunks").unwrap() += n;
        *c.get_mut(if rechunked { "rechunked" } else { "unchanged" }).unwrap() += 1;
    }
    Ok(keys.iter().map(|k| (*k, c[k])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_tag() {
        assert_eq!(pick_latest(&["1.9.0", "1.10.0", "devex_only-1.0.0"]), "1.10.0");
        assert_eq!(pick_latest(&["v2.0.0", "v2.0.0-rc1"]), "v2.0.0");
        assert_eq!(pick_latest(&["modules/a_v0.2.0", "modules/a_v0.10.0"]), "modules/a_v0.10.0");
        assert_eq!(pick_latest(&["main"]), "main");
        assert_eq!(pick_latest(&[]), "-");
    }

    #[test]
    fn sources() {
        let n = |s: &str| normalize(Some(s));
        assert_eq!(n("git@github.com:tkww/s3-module-tf.git?ref=tags/1.2.0").1, "tkww/s3-module-tf");
        assert_eq!(n("git@github.com:tkww/s3-module-tf.git?ref=tags/1.2.0").3, "1.2.0");
        assert_eq!(n("git::https://github.com/tkww/m.git//sub?ref=v1").0, "other"); // as Python: the first // is the scheme's
        assert_eq!(n("git::git@github.com:tkww/m.git//sub?ref=v1").2, "sub");
        assert_eq!(n("terraform-aws-modules/vpc/aws").0, "registry");
        assert_eq!(n("../x").0, "local");
    }
}
