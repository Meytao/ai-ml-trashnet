import { defineStore } from 'pinia'
import { ref } from 'vue'
import { getClasses, type ClassInfo } from '@/api/classes'

export const useAppStore = defineStore('app', () => {
  const classes = ref<ClassInfo[]>([])
  const loaded = ref(false)

  const loadClasses = async () => {
    if (loaded.value) return
    classes.value = await getClasses()
    loaded.value = true
  }

  return { classes, loaded, loadClasses }
})
