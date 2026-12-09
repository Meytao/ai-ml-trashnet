// Ambient declaration for element-plus' untyped `.mjs` locale files
// (TS7016: Could not find a declaration file for module 'element-plus/dist/locale/...')
declare module 'element-plus/dist/locale/*' {
  import type { Language } from 'element-plus/es/locale'
  const locale: Language
  export default locale
}
