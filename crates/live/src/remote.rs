//! A page to change the settings from a phone or another computer, over HTTP.
//!
//! The page sends each change as a request, and the program sends all values to every open page as
//! server-sent events. Only who knows the key in the address gets either.
use crate::settings::{Controls, Setting, Spec};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Error, Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream, UdpSocket};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const DEFAULT_PORT: u16 = 8080;
const PAGE: &str = include_str!("remote.html");
/// Most connections at once. Each open page holds one.
const CONNECTIONS: usize = 32;
/// Most bytes of a request that are read.
const LONGEST: u64 = 8192;
/// Between looks for changes to send.
const LOOK: Duration = Duration::from_millis(50);
/// After this time a page is sent something in any case, which shows whether it is still there.
const BEAT: Duration = Duration::from_secs(5);

/// Serves the page in the background and returns its address.
pub fn serve(port: u16, controls: Arc<Controls>) -> Result<String, String> {
    let explain = |e: Error| format!("cannot open the remote page on port {port}: {e}");
    let listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, port)).map_err(explain)?;
    let port = listener.local_addr().map_err(explain)?.port();
    let key: Arc<str> = random_key().map_err(explain)?.into();
    let address = format!("http://{}:{port}/?key={key}", own_address());
    std::thread::spawn(move || {
        let open = Arc::new(());
        for stream in listener.incoming() {
            let Ok(stream) = stream else {
                // For example too many open files. Trying again at once would keep a core busy.
                std::thread::sleep(LOOK);
                continue;
            };
            if Arc::strong_count(&open) > CONNECTIONS {
                continue;
            }
            let (key, controls, open) = (key.clone(), controls.clone(), open.clone());
            std::thread::spawn(move || {
                // Fails when the other side goes, which is no reason to say anything.
                let _ = answer(stream, &key, &controls);
                drop(open);
            });
        }
    });
    Ok(address)
}

/// Forty random bits, short enough to type.
fn random_key() -> Result<String, Error> {
    // Without letters and digits that look alike.
    const SIGNS: &[u8; 32] = b"abcdefghijkmnpqrstuvwxyz23456789";
    let mut bytes = [0; 8];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(bytes
        .map(|b| char::from(SIGNS[usize::from(b % 32)]))
        .iter()
        .collect())
}

/// Address of this computer in the local network.
fn own_address() -> IpAddr {
    // Nothing is sent. The system only chooses the address it would send from.
    let find = || {
        let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
        socket.connect((Ipv4Addr::new(192, 0, 2, 1), 9))?;
        socket.local_addr()
    };
    find().map_or(Ipv4Addr::LOCALHOST.into(), |a| a.ip())
}

fn answer(mut stream: TcpStream, key: &str, controls: &Controls) -> Result<(), Error> {
    stream.set_read_timeout(Some(BEAT))?;
    stream.set_write_timeout(Some(BEAT))?;
    stream.set_nodelay(true)?;
    let mut lines = BufReader::new(stream.try_clone()?.take(LONGEST)).lines();
    let request = lines.next().transpose()?.unwrap_or_default();
    // Closing with unread data would cut off the answer.
    for line in lines {
        if line?.is_empty() {
            break;
        }
    }
    let mut words = request.split(' ');
    let (method, target) = (words.next(), words.next().unwrap_or_default());
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut fields = query.split('&').filter_map(|f| f.split_once('='));
    if !fields.clone().any(|f| f == ("key", key)) {
        return reply(
            &mut stream,
            "403 Forbidden",
            "text/plain",
            "The key is missing or wrong. The piano shows the full address when it starts.",
        );
    }
    match (method, path) {
        (Some("GET"), "/") => {
            let page = PAGE.replace("/*SETTINGS*/", &specs());
            reply(&mut stream, "200 OK", "text/html; charset=utf-8", &page)
        }
        (Some("GET"), "/events") => {
            let who = stream.peer_addr()?.ip();
            eprintln!("Remote page open on {who}");
            let end = send_events(&mut stream, controls);
            eprintln!("Remote page closed on {who}");
            end
        }
        (Some("POST"), "/set") => {
            let change = fields.find_map(|(name, value)| {
                let setting = Setting::ALL.into_iter().find(|s| s.spec().name == name)?;
                Some((setting, value.parse().ok()?))
            });
            match change {
                Some((setting, value)) => {
                    controls.set(setting, value);
                    reply(&mut stream, "204 No Content", "text/plain", "")
                }
                None => reply(&mut stream, "400 Bad Request", "text/plain", "No setting"),
            }
        }
        _ => reply(&mut stream, "404 Not Found", "text/plain", "Not found"),
    }
}

fn reply(stream: &mut TcpStream, status: &str, kind: &str, body: &str) -> Result<(), Error> {
    // The page is all there is to load, and no other site may show it or learn its address.
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\nReferrer-Policy: no-referrer\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; \
         script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all((head + body).as_bytes())
}

/// Sends all values at once and after each change, until the page is closed.
fn send_events(stream: &mut TcpStream, controls: &Controls) -> Result<(), Error> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n\
          Connection: close\r\n\r\nretry: 1000\n\n",
    )?;
    let mut last = None;
    let mut sent = Instant::now();
    loop {
        let now = (controls.values(), controls.figures());
        if last.as_ref() != Some(&now) || sent.elapsed() > BEAT {
            let (values, f) = &now;
            let event = format!(
                "data: {{\"values\":{values:?},\"engine\":{},\"load\":{:.0},\"dropouts\":{},\"latency\":{:.0}}}\n\n",
                f.engine, f.load, f.dropouts, f.latency
            );
            stream.write_all(event.as_bytes())?;
            sent = Instant::now();
            last = Some(now);
        }
        std::thread::sleep(LOOK);
    }
}

/// The table of settings as JSON. No text in it needs escaping.
fn specs() -> String {
    let mut out = String::from("[");
    for (i, setting) in Setting::ALL.into_iter().enumerate() {
        let Spec {
            name,
            label,
            unit,
            range,
            choices,
        } = setting.spec();
        let comma = if i > 0 { "," } else { "" };
        let _ = write!(
            out,
            "{comma}{{\"name\":{name:?},\"label\":{label:?},\"unit\":{unit:?},\"range\":{range:?},\"choices\":{choices:?}}}"
        );
    }
    out + "]"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{Message, Queue};
    use std::sync::mpsc::channel;

    /// Sends a request line to the address and returns the connection.
    fn ask(address: &str, method: &str, target: &str) -> BufReader<TcpStream> {
        let port: u16 = address
            .split([':', '/'])
            .find_map(|p| p.parse().ok())
            .unwrap();
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        stream.set_read_timeout(Some(BEAT)).unwrap();
        write!(stream, "{method} {target} HTTP/1.1\r\nHost: piano\r\n\r\n").unwrap();
        BufReader::new(stream)
    }

    fn all(mut connection: BufReader<TcpStream>) -> String {
        let mut text = String::new();
        connection.read_to_string(&mut text).unwrap();
        text
    }

    #[test]
    fn only_who_knows_the_key_sees_and_changes_settings() {
        let queue = Arc::new(Queue::new());
        let (send, _engine) = channel();
        let controls = Controls::new(Controls::defaults(), queue.clone(), send);
        let address = serve(0, Arc::new(controls)).unwrap();
        let key = address.split_once("key=").unwrap().1;
        for target in ["/", "/?key=", "/events?key=wrong", "/set?volume=-50"] {
            assert!(all(ask(&address, "POST", target)).starts_with("HTTP/1.1 403"));
        }
        assert_eq!(queue.receive(), None);

        let page = all(ask(&address, "GET", &format!("/?key={key}")));
        assert!(page.starts_with("HTTP/1.1 200") && page.contains("\"name\":\"pedal-noise\""));

        let mut events = ask(&address, "GET", &format!("/events?key={key}")).lines();
        let mut next = || loop {
            let line = events.next().unwrap().unwrap();
            if line.starts_with("data: ") {
                return line;
            }
        };
        assert!(next().contains("\"values\":[0, -100, "));
        // A change needs POST, so that no link can cause one.
        let change = format!("/set?key={key}&volume=-50");
        assert!(all(ask(&address, "GET", &change)).starts_with("HTTP/1.1 404"));
        assert!(all(ask(&address, "POST", &change)).starts_with("HTTP/1.1 204"));
        assert_eq!(queue.receive(), Some(Message::Set(Setting::Volume, -50)));
        assert!(next().contains("\"values\":[0, -50, "));
        for wrong in ["volume=loud", "volume=99999", "unknown=1"] {
            let target = format!("/set?key={key}&{wrong}");
            assert!(all(ask(&address, "POST", &target)).starts_with("HTTP/1.1 400"));
        }
    }
}
