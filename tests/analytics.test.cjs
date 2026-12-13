const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync, readdirSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

const site = 'https://facemask-detection.com';
const id = 'G-ZJ6JEE5PWX';
const key = 'wearmask.analytics.v1';
const docs = join(__dirname, '..', 'docs');
const read = file => readFileSync(join(docs, file), 'utf8');
const source = read('static/js/analytics.js');
const flush = () => new Promise(resolve => setImmediate(resolve));

// Capture the browser's outbound commands without executing any third-party code.
function visit({ origin = site, trace = 'loc=US', saved, blocked = false, offline = false } = {}) {
    const scripts = [], cookies = [], requests = [], events = {};
    const element = () => ({
        setAttribute(name, value) { this[name] = value; },
        addEventListener(name, fn) { this[name] = fn; },
        appendChild(node) { node.parentNode = this; },
        prepend(node) { node.parentNode = this; },
        focus() {},
        scrollIntoView() {}
    });
    const main = element(), footer = element(), panel = element();
    const allow = element(), decline = element(), settings = element();
    panel.querySelector = selector => selector.includes('allow') ? allow : decline;
    const document = {
        title: 'WearMask', referrer: 'https://www.google.com/search?q=private',
        head: { appendChild: script => scripts.push(script) },
        set cookie(value) { cookies.push(value); },
        getElementById: name => name === 'main-content' ? main : null,
        querySelector: selector => selector.includes('canonical') ? { href: site + '/about/' } : footer,
        createElement: tag => ({ section: panel, button: settings })[tag] || element()
    };
    const window = { addEventListener(name, fn) { events[name] = fn; } };
    const context = {
        window, document, URL, AbortController, setTimeout, clearTimeout,
        location: new URL(origin + '/about/?lang=en&token=private#fragment'),
        localStorage: {
            getItem() { if (blocked) throw Error(); return saved; },
            setItem(name, value) { if (blocked) throw Error(); assert.equal(name, key); saved = value; }
        },
        async fetch(url, options) {
            requests.push({ url, options });
            if (offline) throw Error('offline');
            return { ok: true, headers: new Map([['content-type', 'text/plain']]), text: async () => trace };
        }
    };
    vm.runInNewContext(source, context);
    return { window, scripts, cookies, requests, panel, settings, allow, decline, events,
        commands: name => (window.dataLayer || []).filter(args => args[0] === name),
        saved: () => saved, setStoredChoice: value => { saved = value; } };
}

test('all canonical HTML pages include analytics once and provide localized controls', () => {
    const pages = [...read('sitemap.xml').matchAll(/<loc>([^<]+\/)\s*<\/loc>/g)];
    assert.equal(pages.length, 4);
    for (const [, url] of pages) {
        const html = read(new URL(url).pathname + 'index.html');
        assert.equal(html.match(/static\/js\/analytics\.js/g)?.length, 1, url);
        assert.match(html, /class="site-footer-nav"/);
        assert.match(html, /id="main-content"/);
        assert.doesNotMatch(html, /googletagmanager\.com|gtag\(/);
    }
    const locales = readdirSync(join(docs, 'i18n')).filter(file => file.endsWith('.json'));
    for (const locale of locales) {
        const { analytics } = JSON.parse(read('i18n/' + locale));
        for (const name of ['prompt','allow','decline','settings','details','use','control','regional','google']) {
            assert.ok(analytics[name].trim(), locale + '/' + name);
        }
    }
});

test('only three countries start with cookies and no trace or query data enters GA', async () => {
    for (const code of ['US','AU','NZ','FR','CN','GB','XX','']) {
        const v = visit({ trace: 'ip=private\r\nloc=' + code + '\r\n' });
        await flush();
        const grant = ['US','AU','NZ'].includes(code);
        assert.equal(v.requests[0].url, '/cdn-cgi/trace');
        assert.equal(v.requests[0].options.credentials, 'omit');
        assert.equal(v.scripts.length, 1);
        assert.equal(v.scripts[0].src, 'https://www.googletagmanager.com/gtag/js?id=' + id);
        assert.equal(v.panel.hidden, grant);
        const [command, action, consent] = v.window.dataLayer[0];
        assert.equal(command, 'consent');
        assert.equal(action, 'default');
        assert.equal(consent.analytics_storage, grant ? 'granted' : 'denied');
        for (const field of ['ad_storage','ad_user_data','ad_personalization']) assert.equal(consent[field], 'denied');
        const [, stream, config] = v.commands('config')[0];
        assert.equal(stream, id);
        assert.equal(config.page_location, site + '/about/');
        assert.equal(config.page_referrer, 'https://www.google.com/');
        assert.equal(config.allow_google_signals, false);
        assert.equal(config.allow_ad_personalization_signals, false);
        assert.doesNotMatch(JSON.stringify(v.window.dataLayer), /private|fragment|snapshot|camera|canvas/);
    }
});

test('unknown, ambiguous or unavailable location starts cookieless', async () => {
    for (const options of [{ offline: true }, { trace: 'loc=US\nloc=GB' }, { trace: 'notloc=US' }, { trace: '' }]) {
        const v = visit(options);
        await flush();
        assert.equal(v.commands('consent')[0][2].analytics_storage, 'denied');
        assert.equal(v.cookies.length, 0);
        assert.equal(v.scripts.length, 1);
    }
});

test('permission changes do not duplicate page views and opt-out survives a new visit', async () => {
    const v = visit({ trace: 'loc=DE' });
    await flush();
    v.allow.click();
    assert.equal(v.commands('consent').at(-1)[2].analytics_storage, 'granted');
    const returning = visit({ saved: v.saved() });
    assert.equal(returning.requests.length, 0);
    assert.equal(returning.commands('consent')[0][2].analytics_storage, 'granted');
    v.settings.click();
    v.decline.click();
    assert.equal(v.window['ga-disable-' + id], true);
    assert.equal(v.commands('consent').at(-1)[2].analytics_storage, 'denied');
    assert.ok(v.cookies.some(value => value.startsWith('_ga_ZJ6JEE5PWX=; Max-Age=0')));
    assert.ok(v.cookies.every(value => value.startsWith('_ga')));
    assert.equal(v.scripts.length, 1);
    assert.equal(v.commands('config').length, 1);
    const declined = visit({ saved: v.saved() });
    await flush();
    assert.equal(declined.requests.length, 0);
    assert.equal(declined.scripts.length, 0);
    declined.settings.click();
    declined.allow.click();
    assert.equal(declined.scripts.length, 1);
});

test('a manual choice wins over an outstanding country lookup, even without storage', async () => {
    const v = visit({ blocked: true });
    v.settings.click();
    v.decline.click();
    await flush();
    assert.equal(v.window['ga-disable-' + id], true);
    assert.equal(v.scripts.length, 0);
});

test('expired permissions are checked again and another tab can stop measurement', async () => {
    const saved = JSON.stringify({ allowed: true, expires: Date.now() - 1000 });
    const v = visit({ saved, trace: 'loc=FR' });
    await flush();
    assert.equal(v.commands('consent')[0][2].analytics_storage, 'denied');
    v.allow.click();
    assert.equal(v.window['ga-disable-' + id], false);
    // Simulate a different tab writing the shared setting.
    v.setStoredChoice(JSON.stringify({ allowed: false }));
    v.events.storage({ key });
    assert.equal(v.window['ga-disable-' + id], true);
    assert.equal(v.commands('config').length, 1);
});

test('development and fork origins never load analytics', async () => {
    for (const origin of ['http://localhost:8888', 'https://example.org']) {
        const v = visit({ origin });
        await flush();
        assert.equal(v.requests.length + v.scripts.length, 0);
    }
});
