const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const site = 'https://facemask-detection.com/';
const docs = join(__dirname, '..', 'docs');
const read = file => readFileSync(join(docs, file), 'utf8');
const entries = [...read('sitemap.xml').matchAll(/<loc>([^<]+)<\/loc>\s*<lastmod>([^<]+)<\/lastmod>/g)]
    .map(([, url, lastmod]) => ({ url, lastmod, file: url.slice(site.length) + 'index.html' }));

function graph(html) {
    const blocks = [...html.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)];
    return blocks.flatMap(([, json]) => {
        const data = JSON.parse(json);
        return data['@graph'] || [data];
    });
}

test('the sitemap lists only HTML pages, each with a lastmod', () => {
    assert.ok(entries.length > 0);
    assert.equal(entries.length, [...read('sitemap.xml').matchAll(/<loc>/g)].length);
    for (const { url } of entries) assert.match(url, /\/$/, url);
});

test('each page states the sitemap lastmod as its dateModified', () => {
    for (const { url, lastmod, file } of entries) {
        const dated = graph(read(file)).filter(node => node.dateModified);
        assert.equal(dated.length, 1, url);
        assert.equal(dated[0].dateModified, lastmod, url);
    }
});

test('pages link home as a directory, not index.html', () => {
    for (const { url, file } of entries) {
        assert.doesNotMatch(read(file), /href="(\.\.\/)?index\.html"/, url);
    }
});

test('images declare their dimensions', () => {
    for (const { url, file } of entries) {
        for (const [img] of read(file).matchAll(/<img\b[^>]*>/g)) {
            assert.match(img, /\bwidth="\d+"/, url + ' ' + img);
            assert.match(img, /\bheight="\d+"/, url + ' ' + img);
        }
    }
});
