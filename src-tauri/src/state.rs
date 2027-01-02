//! One cache per Python process. Revisions are per window, so a main-only
//! progress update never creates a gap in the ticker's event stream.
use serde_json::{json, Map, Value};

const TICKER_FIELDS: &[&str] = &[
    "watchlist",
    "tickerSymbols",
    "quotes",
    "trends",
    "trendRule",
    "signals",
    "threshold",
    "error",
];

#[derive(Default)]
pub struct Cache {
    pub generation: u64,
    data: Map<String, Value>,
    main_revision: u64,
    ticker_revision: u64,
}

fn ticker_fields(values: &Map<String, Value>) -> Map<String, Value> {
    TICKER_FIELDS
        .iter()
        .filter_map(|key| {
            values
                .get(*key)
                .map(|value| (key.to_string(), value.clone()))
        })
        .collect()
}

impl Cache {
    fn frame(&self, revision: u64, initial: bool, data: &Map<String, Value>) -> Value {
        json!({"generation":self.generation, "revision":revision, "initial":initial, "data":data})
    }

    pub fn snapshot(&self, ticker: bool) -> Value {
        if ticker {
            self.frame(self.ticker_revision, true, &ticker_fields(&self.data))
        } else {
            self.frame(self.main_revision, true, &self.data)
        }
    }

    pub fn apply(&mut self, initial: bool, fields: &Map<String, Value>) -> (Value, Option<Value>) {
        if initial {
            self.data.clear();
        }
        // A watchlist change always includes all surviving quotes. Other quote
        // patches contain only symbols updated since the last emission.
        for (key, value) in fields {
            if !initial
                && (matches!(key.as_str(), "data" | "jobs")
                    || (key == "quotes" && !fields.contains_key("watchlist")))
            {
                if let (Some(Value::Object(entries)), Value::Object(delta)) =
                    (self.data.get_mut(key), value)
                {
                    for (name, item) in delta {
                        if item.is_null() {
                            entries.remove(name);
                        } else {
                            entries.insert(name.clone(), item.clone());
                        }
                    }
                    continue;
                }
            }
            self.data.insert(key.clone(), value.clone());
        }
        self.main_revision += 1;
        let main = self.frame(self.main_revision, initial, fields);
        let ticker = ticker_fields(fields);
        let event = (!ticker.is_empty()).then(|| {
            self.ticker_revision += 1;
            self.frame(self.ticker_revision, initial, &ticker)
        });
        (main, event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_revisions_and_quote_deltas() {
        let mut cache = Cache::default();
        let init = json!({"watchlist":["BTC","ETH"],"quotes":{"BTC":1,"ETH":2},
            "markets":["SOL"],"models":[{"version":"v1"}],"data":{"BTC":1,"ETH":2},"jobs":{}});
        let (_, first) = cache.apply(true, init.as_object().unwrap());
        let first = first.unwrap();
        assert_eq!(first["revision"], 1);
        for key in ["markets", "models", "data"] {
            assert!(first["data"].get(key).is_none());
        }
        let (_, event) = cache.apply(false, json!({"jobs":{"BTC":{}}}).as_object().unwrap());
        assert!(event.is_none());
        let patch = json!({"quotes":{"BTC":3}});
        let (main, ticker) = cache.apply(false, patch.as_object().unwrap());
        assert_eq!(main["revision"], 3);
        let ticker = ticker.unwrap();
        assert_eq!(ticker["revision"], 2);
        assert_eq!(ticker["data"], patch);
        assert_eq!(
            cache.snapshot(true)["data"]["quotes"],
            json!({"BTC":3,"ETH":2})
        );
        let progress = json!({"data":{"BTC":3,"ETH":null},"jobs":{"ETH":{}}});
        assert!(cache
            .apply(false, progress.as_object().unwrap())
            .1
            .is_none());
        assert_eq!(cache.snapshot(false)["data"]["data"], json!({"BTC":3}));
        assert_eq!(
            cache.snapshot(false)["data"]["jobs"],
            json!({"BTC":{},"ETH":{}})
        );
        let removal = json!({"watchlist":["ETH"],"quotes":{"ETH":2}});
        cache.apply(false, removal.as_object().unwrap());
        assert_eq!(cache.snapshot(false)["data"]["quotes"], json!({"ETH":2}));
    }

    #[test]
    fn ticker_receives_display_rule_updates() {
        let mut cache = Cache::default();
        let initial = json!({"trendRule":{"mode":"hidden"}});
        let (_, event) = cache.apply(true, initial.as_object().unwrap());
        assert_eq!(event.unwrap()["data"]["trendRule"], initial["trendRule"]);

        let patch = json!({"trendRule":{"mode":"strategy"}});
        let (_, event) = cache.apply(false, patch.as_object().unwrap());
        assert_eq!(event.unwrap()["data"], patch);
    }

    #[test]
    fn ticker_receives_membership_updates_without_quotes() {
        let mut cache = Cache::default();
        let initial = json!({
            "watchlist": ["BTC", "ETH"],
            "tickerSymbols": ["BTC", "ETH"],
            "quotes": {"BTC": 1, "ETH": 2}
        });
        cache.apply(true, initial.as_object().unwrap());

        let patch = json!({"tickerSymbols": ["ETH"]});
        let (main, ticker) = cache.apply(false, patch.as_object().unwrap());
        assert_eq!(main["revision"], 2);
        let ticker = ticker.unwrap();
        assert_eq!(ticker["revision"], 2);
        assert_eq!(ticker["data"], patch);
        assert_eq!(
            cache.snapshot(true)["data"]["tickerSymbols"],
            json!(["ETH"])
        );
        assert_eq!(cache.snapshot(true)["data"]["quotes"], initial["quotes"]);
        assert_eq!(
            cache.snapshot(false)["data"]["tickerSymbols"],
            json!(["ETH"])
        );
    }
}
