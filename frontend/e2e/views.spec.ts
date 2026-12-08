import AxeBuilder from '@axe-core/playwright'
import { expect, test } from '@playwright/test'
import { fakeServer } from './fake'

const ROUTES = ['hive', 'chat', 'live', 'audio', 'models', 'worker', 'benchmarks', 'logs', 'settings']
const SIZES = [{ width: 360, height: 740 }, { width: 768, height: 1024 }, { width: 1440, height: 900 }]

for (const size of SIZES) {
  test.describe(`${size.width}px`, () => {
    test.use({ viewport: size })
    for (const route of ROUTES) {
      test(route, async ({ page }) => {
        const errors: string[] = []
        page.on('pageerror', (e) => errors.push(e.message))
        page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
        await fakeServer(page)
        await page.goto(`/#/${route}`)
        await expect(page.locator('main')).not.toContainText('Caricamento')
        await expect(page.locator('main')).not.toBeEmpty()
        await page.evaluate(() => document.fonts.ready)
        await page.screenshot({ path: `test-results/viste/${route}-${size.width}.png` })
        const wide = await page.evaluate(() => [...document.querySelectorAll('main, .page, .hive, .device, .device-body, .slot, .chat-main, .live, .switch, .model')].filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => e.className || e.tagName))
        expect(wide, 'elementi più larghi dello schermo').toEqual([])
        expect(errors).toEqual([])
      })
    }
  })
}

for (const colorScheme of ['light', 'dark'] as const) {
  test.describe(`accessibilità, tema ${colorScheme}`, () => {
    test.use({ viewport: { width: 1280, height: 860 }, colorScheme })
    for (const route of ROUTES) {
      test(route, async ({ page }) => {
        await fakeServer(page)
        await page.goto(`/#/${route}`)
        await expect(page.locator('main')).not.toContainText('Caricamento')
        const { violations } = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze()
        expect(violations.map((v) => `${v.id}: ${v.nodes.slice(0, 3).map((n) => `${n.target.join(' ')} (${n.any[0]?.message ?? ''})`).join(', ')}`)).toEqual([])
      })
    }
  })
}

test('dal telefono: menu, chat e ritorno all’arnia', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 })
  await fakeServer(page)
  await page.goto('/')
  await page.getByRole('button', { name: 'Altro' }).click()
  await page.getByRole('link', { name: 'Modelli' }).click()
  await expect(page.getByRole('heading', { name: 'Modelli', level: 1 })).toBeVisible()
  await page.getByRole('link', { name: 'Chat' }).click()
  await page.getByLabel('Messaggio', { exact: true }).fill('Ciao')
  await page.getByRole('button', { name: 'Invia' }).click()
  await expect(page.getByRole('cell', { name: '2' })).toBeVisible()
  await page.getByRole('link', { name: 'Arnia' }).click()
  await expect(page.getByRole('heading', { name: 'GPU integrata' })).toBeVisible()
})
