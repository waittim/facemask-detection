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
const i18n = read('static/js/i18n.js');
const locales = readdirSync(join(docs, 'i18n')).filter(file => file.endsWith('.json'));
const flush = () => new Promise(resolve => setImmediate(resolve));

// Capture the browser's outbound commands without executing any third-party code.
function visit({ origin = site, trace = 'loc=US', saved, blocked = false, offline = false } = {}) {
    const scripts = [], cookies = [], requests = [], events = {};
    const element = () => ({
        getAttribute(name) { return this[name]; },
        setAttribute(name, value) { this[name] = value; },
        addEventListener(name, fn) { this[name] = fn; },
        appendChild(node) { node.parentNode = this; },
        prepend(node) { node.parentNode = this; },
        focus() {},
        scrollIntoView() {}
    });
    const main = element(), footer = element(), panel = element(), message = element();
    const allow = element(), decline = element(), settings = element();
    panel.querySelector = selector => ({
        '#analytics-message': message,
        '[data-i18n="analytics.allow"]': allow,
        '[data-i18n="analytics.decline"]': decline
    })[selector];
    const document = {
        title: 'WearMask', referrer: 'https://www.google.com/search?q=private',
        documentElement: element(),
        querySelectorAll: selector => selector === '[data-i18n]' ? [message, settings] : [],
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
    vm.createContext(context);
    vm.runInContext(source, context);
    function translate(locale) {
        if (!window.WearMaskI18n) vm.runInContext(i18n, context);
        const { analytics } = JSON.parse(read('i18n/' + locale));
        window.WearMaskI18n.applyTranslations({ analytics });
        return analytics;
    }
    return { window, scripts, cookies, requests, panel, message, settings, allow, decline, events, translate,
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
    assert.equal(locales.length, 10);
    for (const locale of locales) {
        const { analytics } = JSON.parse(read('i18n/' + locale));
        for (const name of ['pending','prompt','regionalEnabled','enabled','disabled','onDevice',
            'allow','decline','settings','details','use','control','regional','google']) {
            assert.ok(analytics[name].trim(), locale + '/' + name);
        }
        if (locale === 'en.json') {
            for (const name of ['pending','prompt','regionalEnabled','enabled','disabled','onDevice','allow','decline','details']) {
                assert.ok(source.includes(analytics[name]), 'English fallback for ' + name);
            }
        }
    }
});

test('footer follows permission changes and language switches in every locale', async () => {
    const v = visit({ trace: 'loc=DE' });
    await flush();
    function check(state) {
        assert.equal(v.panel.hidden, false);
        assert.equal(v.settings['aria-expanded'], 'true');
        assert.equal(v.message['data-i18n'], 'analytics.' + state);
        assert.equal(v.allow['aria-pressed'], String(state === 'enabled'));
        assert.equal(v.decline['aria-pressed'], String(state === 'disabled'));
        for (const locale of locales) {
            const copy = v.translate(locale);
            assert.equal(v.message.textContent, copy[state], locale);
        }
    }
    check('prompt');
    v.settings.click();
    check('prompt');
    for (const [button, state] of [[v.allow, 'enabled'], [v.decline, 'disabled']]) {
        const zh = v.translate('zh.json');
        button.click();
        assert.equal(v.panel.hidden, true);
        v.settings.click();
        assert.equal(v.message.textContent, zh[state]);
        check(state);
        const returning = visit({ saved: v.saved() });
        returning.settings.click();
        assert.equal(returning.message['data-i18n'], 'analytics.' + state);
    }
    assert.equal(v.commands('config').length, 1);
});

test('open footer distinguishes regional defaults from consent, even if a lookup or another tab updates it', async () => {
    const v = visit();
    v.settings.click();
    const zh = v.translate('zh.json');
    await flush();
    assert.equal(v.panel.hidden, false);
    assert.equal(v.message.textContent, zh.regionalEnabled);
    assert.equal(v.allow['aria-pressed'], 'true');
    for (const allowed of [true, false]) {
        v.setStoredChoice(JSON.stringify({ allowed, expires: Date.now() + 60000 }));
        v.events.storage({ key });
        assert.equal(v.panel.hidden, false);
        assert.equal(v.message.textContent, allowed ? zh.enabled : zh.disabled);
        assert.equal(v.decline['aria-pressed'], String(!allowed));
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
        assert.equal(v.message['data-i18n'], grant ? 'analytics.regionalEnabled' : 'analytics.prompt');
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
