import { getClinicalDataPath } from '@/lib/config'
import fs from 'fs'
import { NextRequest, NextResponse } from 'next/server'

export async function GET(request: NextRequest) {
  try {
    const { searchParams } = new URL(request.url)
    const patientId = searchParams.get('patient_id')

    const clinicalDataPath = getClinicalDataPath('2025', 'surgery')
    if (!fs.existsSync(clinicalDataPath)) {
      return NextResponse.json({ error: 'Clinical data file not found' }, { status: 404 })
    }

    const fileContent = fs.readFileSync(clinicalDataPath, 'utf-8')
    const allData: Record<string, any> = JSON.parse(fileContent)

    // If a specific patient_id is requested, return only that patient's data
    if (patientId) {
      const patientData = allData[patientId] ?? null
      return NextResponse.json({ [patientId]: patientData })
    }

    // Otherwise return all clinical data
    return NextResponse.json(allData)
  } catch (error) {
    console.error('Error reading clinical data:', error)
    return NextResponse.json({ error: 'Internal Server Error' }, { status: 500 })
  }
}
